package main

// `lightllama update [--check] [--force] [--version vX.Y.Z] [--build auto|cpu|metal] [--with-mlx]`
//
// Self-update from the project's GitHub Releases
// (dunkelness/lightllama), designed fail-closed:
//
//   - --check only reads release metadata; it writes nothing.
//   - The asset for this OS/arch is downloaded over HTTPS from
//     GitHub hosts only (redirects re-validated), size-capped,
//     and its SHA-256 must match the release's checksums.txt
//     (and the API asset digest when present) before anything
//     is extracted or replaced. Missing checksums/entry, a
//     mismatch, or a wrong-platform binary magic all abort
//     with the current binary untouched.
//   - Downloaded code is never executed during update (no
//     smoke-run of the new binary); verification is checksum +
//     platform magic bytes only.
//   - Replacement is atomic (temp file in the same directory +
//     rename) with the previous binary kept as <exe>.bak for
//     manual rollback; a failed rename restores it.
//
// Asset-name contract (shared with install.sh/install.ps1 and
// the Makefile `release` target; see docs/release.md):
//   lightllama_<tag>_<os>_<arch>.tar.gz   (windows: .zip)
//   lightllama-<os>-<arch>[.exe]          (raw fallback)
//   lightllama-binaries.zip               (all-platforms fallback,
//                                          inner checksums verified)
//   checksums.txt                         (sha256, required)
//
// Checksums prove integrity against the release page, not
// authenticity (binaries are unsigned; no minisign key is
// published yet — see README "Install").

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/dunkelness/lightllama/internal/gpu"
)

const (
	updateRepo       = "dunkelness/lightllama"
	updateAPIDefault = "https://api.github.com/repos/" + updateRepo
	// Main-channel source tarball. GitHub serves branch tarballs
	// from codeload.github.com (not github.com), so validateURL
	// must allow that exact host or `update --channel main`
	// refuses its own download.
	updateMainTarballURL = "https://codeload.github.com/" + updateRepo + "/tar.gz/refs/heads/main"
	// Generous caps: release archives are a few MB today; the
	// all-platforms zip is tens of MB. Caps stop a hostile or
	// broken endpoint from filling the disk.
	updateMaxAssetBytes  = 512 << 20
	updateMaxBinaryBytes = 512 << 20
	updateMaxMetaBytes   = 4 << 20
)

const updateUsage = `usage: lightllama update [--check] [--force] [--version vX.Y.Z] [--channel auto|release|main] [--build auto|cpu|metal] [--with-mlx]

Checks the latest GitHub Release of dunkelness/lightllama and,
unless --check is given, downloads the prebuilt binary for this
platform, verifies its SHA-256 against the release checksums.txt
(fail-closed), and atomically replaces the current executable,
keeping the previous one as <exe>.bak for rollback.

  --check          only report whether an update exists; write nothing
  --force          reinstall even if already current, or downgrade
  --version vX.Y.Z update to a specific release tag instead of latest
  --channel main   build latest main from source (needs Go)
                   Apple Silicon with Go prefers this to a CPU-only release
  --build auto     source build: Metal on Apple Silicon with Xcode tools,
                   CPU otherwise (never silently downgrade installed Metal)
  --build metal    require Apple Silicon / Xcode SDK and a Metal-enabled
                   source build; an error leaves the current executable intact
  --build cpu      force portable CPU-only source build
  --with-mlx       also provision mlx-lm in an isolated Python environment
                   (Apple Silicon only; --check never installs anything)`

type updateOptions struct {
	check   bool
	force   bool
	version string // "" = latest
	channel string // "", "auto", "release", "main"
	build   string // "", "auto", "cpu", "metal" (source only)
	withMLX bool
}

var errNoRelease = errors.New("no GitHub Release published")

func parseUpdateArgs(args []string) (updateOptions, error) {
	var o updateOptions
	for i := 0; i < len(args); i++ {
		switch a := args[i]; {
		case a == "--check" || a == "-n" || a == "--dry-run":
			o.check = true
		case a == "--force" || a == "-f":
			o.force = true
		case a == "--version":
			if i+1 >= len(args) {
				return o, fmt.Errorf("--version needs a value\n%s", updateUsage)
			}
			i++
			o.version = args[i]
		case strings.HasPrefix(a, "--version="):
			o.version = strings.TrimPrefix(a, "--version=")
		case a == "--channel":
			if i+1 >= len(args) {
				return o, fmt.Errorf("--channel needs a value\n%s", updateUsage)
			}
			i++
			o.channel = args[i]
		case strings.HasPrefix(a, "--channel="):
			o.channel = strings.TrimPrefix(a, "--channel=")
		case a == "--main":
			o.channel = "main"
		case a == "--build":
			if i+1 >= len(args) {
				return o, fmt.Errorf("--build needs a value\n%s", updateUsage)
			}
			i++
			o.build = args[i]
			if o.build == "" {
				return o, fmt.Errorf("--build needs a value")
			}
		case strings.HasPrefix(a, "--build="):
			o.build = strings.TrimPrefix(a, "--build=")
			if o.build == "" {
				return o, fmt.Errorf("--build needs a value")
			}
		case a == "--with-mlx":
			o.withMLX = true
		default:
			return o, fmt.Errorf("unknown update argument %q\n%s", a, updateUsage)
		}
	}
	switch o.channel {
	case "", "auto", "release", "main":
	default:
		return o, fmt.Errorf("invalid --channel %q (want auto, release or main)", o.channel)
	}
	switch o.build {
	case "", "auto", "cpu", "metal":
	default:
		return o, fmt.Errorf("invalid --build %q (want auto, cpu or metal)", o.build)
	}
	if o.build != "" {
		if o.channel == "release" || o.version != "" {
			return o, fmt.Errorf("--build requires the main/source channel, not a prebuilt release")
		}
		o.channel = "main"
	}
	if o.channel == "main" && o.version != "" {
		return o, fmt.Errorf("--channel main cannot be combined with --version")
	}
	if o.version != "" {
		v := strings.TrimSpace(o.version)
		if v == "" || strings.ContainsAny(v, "/\\ \t") {
			return o, fmt.Errorf("invalid --version %q (want e.g. v1.9.0)", o.version)
		}
		if v[0] >= '0' && v[0] <= '9' {
			v = "v" + v
		}
		o.version = v
	}
	return o, nil
}

// updater carries every input the update flow needs so tests can
// point it at an httptest server and a temp executable.
type updater struct {
	apiBase       string // e.g. https://api.github.com/repos/dunkelness/lightllama
	client        *http.Client
	current       string // buildVersion() form: "1.9.0", "dev", "dev+abc1234[-dirty]"
	goos          string
	goarch        string
	exePath       string
	out           io.Writer
	compiledMetal bool
}

func runUpdateCommand(args []string, out io.Writer) error {
	for _, a := range args {
		if a == "--help" || a == "-h" {
			fmt.Fprintln(out, updateUsage)
			return nil
		}
	}
	opts, err := parseUpdateArgs(args)
	if err != nil {
		return err
	}
	if opts.withMLX && (runtime.GOOS != "darwin" || runtime.GOARCH != "arm64") {
		return fmt.Errorf("--with-mlx requires native Apple Silicon (darwin/arm64)")
	}
	if opts.build == "metal" && (runtime.GOOS != "darwin" || runtime.GOARCH != "arm64") {
		return fmt.Errorf("--build metal requires native Apple Silicon (darwin/arm64)")
	}
	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("update: cannot locate current executable: %w", err)
	}
	// Update the real file behind a symlink, not the link itself.
	if resolved, err := filepath.EvalSymlinks(exe); err == nil {
		exe = resolved
	}
	apiBase := strings.TrimRight(os.Getenv("LIGHTLLAMA_UPDATE_API_BASE"), "/")
	if apiBase == "" {
		apiBase = updateAPIDefault
	}
	u := &updater{
		apiBase: apiBase,
		client:  &http.Client{Timeout: 5 * time.Minute},
		current: buildVersion(),
		goos:    runtime.GOOS,
		goarch:  runtime.GOARCH,
		exePath: exe,
		out:     out,
	}
	for _, kind := range gpu.CompiledKinds() {
		if kind == gpu.KindMetal {
			u.compiledMetal = true
		}
	}
	ctx := context.Background()
	if err := u.run(ctx, opts); err != nil {
		return err
	}
	if opts.withMLX {
		if opts.check {
			fmt.Fprintln(out, "MLX: would check/install mlx-lm in an isolated Python environment (no changes with --check)")
		} else if err := setupMLX(ctx, out); err != nil {
			return fmt.Errorf("LightLlama binary update succeeded, but MLX setup did not: %w; retry with lightllama mlx setup", err)
		}
	}
	return nil
}

type ghAsset struct {
	Name               string `json:"name"`
	BrowserDownloadURL string `json:"browser_download_url"`
	Size               int64  `json:"size"`
	Digest             string `json:"digest"` // "sha256:<hex>" when GitHub provides it
}

type ghRelease struct {
	TagName         string    `json:"tag_name"`
	TargetCommitish string    `json:"target_commitish"`
	HTMLURL         string    `json:"html_url"`
	Assets          []ghAsset `json:"assets"`
}

func (u *updater) run(ctx context.Context, opts updateOptions) error {
	_, goErr := exec.LookPath("go")
	if updatePrefersMain(opts, u.goos, u.goarch, goErr == nil, u.compiledMetal) {
		return u.updateFromMain(ctx, opts)
	}
	rel, err := u.fetchRelease(ctx, opts.version)
	if err != nil {
		if errors.Is(err, errNoRelease) && opts.version == "" && opts.channel != "release" {
			fmt.Fprintln(u.out, "no GitHub Release published yet; using main channel (build latest main from source, needs Go)")
			return u.updateFromMain(ctx, opts)
		}
		return err
	}
	latest := strings.TrimSpace(rel.TagName)
	if latest == "" {
		return fmt.Errorf("update: release metadata has no tag_name; refusing to guess a version")
	}
	asset, kind, err := selectUpdateAsset(rel.Assets, latest, u.goos, u.goarch)
	if err != nil {
		return err
	}
	decision, reason := updateDecision(u.current, latest, rel.TargetCommitish, opts.force)
	fmt.Fprintln(u.out, "LightLlama update")
	fmt.Fprintf(u.out, "  current:   %s (%s/%s)\n", u.current, u.goos, u.goarch)
	fmt.Fprintf(u.out, "  available: %s", latest)
	if isCommitSHA(rel.TargetCommitish) {
		fmt.Fprintf(u.out, " (commit %s)", shortSHA(rel.TargetCommitish))
	}
	fmt.Fprintln(u.out)
	fmt.Fprintf(u.out, "  asset:     %s", asset.Name)
	if asset.Size > 0 {
		fmt.Fprintf(u.out, " (%s)", formatBytes(asset.Size))
	}
	fmt.Fprintln(u.out)
	if opts.check {
		if decision {
			fmt.Fprintf(u.out, "↑ update available: %s -> %s. Run `lightllama update` to install it.\n", u.current, latest)
		} else {
			fmt.Fprintf(u.out, "✓ no update: %s\n", reason)
		}
		return nil // --check writes nothing, by construction.
	}
	if !decision {
		fmt.Fprintf(u.out, "✓ already up to date: %s (use --force to reinstall)\n", reason)
		return nil
	}
	if reason != "" {
		fmt.Fprintln(u.out, "note:", reason)
	}
	return u.install(ctx, rel, asset, kind, latest)
}

// updateDecision reports whether to install `latest` over
// `current`, plus a human reason either way. A dev build is
// treated as older than any release (with a warning), unless it
// was built from the release's own commit.
func updateDecision(current, latest, targetCommit string, force bool) (bool, string) {
	if force {
		return true, "--force given"
	}
	cur, curOK := parseVersion(current)
	lat, latOK := parseVersion(latest)
	if !latOK {
		return false, fmt.Sprintf("latest tag %q is not a version I can compare; use --force to install it anyway", latest)
	}
	if !curOK {
		// dev / dev+<rev>[-dirty]
		if rev := devRevision(current); rev != "" && isCommitSHA(targetCommit) &&
			strings.HasPrefix(strings.ToLower(targetCommit), strings.ToLower(rev)) {
			return false, fmt.Sprintf("this dev build is already at the %s commit (%s)", latest, shortSHA(targetCommit))
		}
		return true, fmt.Sprintf("current build %q is a dev build; replacing it with release %s (a dev build could be newer — the old binary is kept as .bak)", current, latest)
	}
	switch cmp := compareVersion(cur, lat); {
	case cmp < 0:
		return true, ""
	case cmp == 0:
		return false, fmt.Sprintf("%s is already installed", latest)
	default:
		return false, fmt.Sprintf("installed %s is newer than %s; refusing to downgrade without --force", current, latest)
	}
}

func devRevision(current string) string {
	rest, ok := strings.CutPrefix(current, "dev+")
	if !ok {
		return ""
	}
	rest = strings.TrimSuffix(rest, "-dirty")
	if rest == "" {
		return ""
	}
	for _, c := range rest {
		if !strings.ContainsRune("0123456789abcdefABCDEF", c) {
			return ""
		}
	}
	return rest
}

func isCommitSHA(s string) bool {
	if len(s) < 7 || len(s) > 40 {
		return false
	}
	for _, c := range s {
		if !strings.ContainsRune("0123456789abcdefABCDEF", c) {
			return false
		}
	}
	return true
}

func shortSHA(s string) string {
	if len(s) > 7 {
		return s[:7]
	}
	return s
}

// parseVersion parses "v1.9.0", "1.9", "1.9.0-rc1" into numeric
// parts plus a prerelease tag ("" for a final release).
func parseVersion(s string) (versionParts, bool) {
	s = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(s), "v"))
	if s == "" {
		return versionParts{}, false
	}
	var v versionParts
	if i := strings.IndexByte(s, '-'); i >= 0 {
		v.pre = s[i+1:]
		s = s[:i]
		if v.pre == "" {
			return versionParts{}, false
		}
	}
	if i := strings.IndexByte(s, '+'); i >= 0 { // build metadata: ignore
		s = s[:i]
	}
	for _, p := range strings.Split(s, ".") {
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 || p == "" {
			return versionParts{}, false
		}
		v.nums = append(v.nums, n)
	}
	if len(v.nums) == 0 {
		return versionParts{}, false
	}
	return v, true
}

type versionParts struct {
	nums []int
	pre  string
}

func compareVersion(a, b versionParts) int {
	for i := 0; i < len(a.nums) || i < len(b.nums); i++ {
		var x, y int
		if i < len(a.nums) {
			x = a.nums[i]
		}
		if i < len(b.nums) {
			y = b.nums[i]
		}
		if x != y {
			if x < y {
				return -1
			}
			return 1
		}
	}
	// A final release outranks its prereleases.
	switch {
	case a.pre == b.pre:
		return 0
	case a.pre == "":
		return 1
	case b.pre == "":
		return -1
	case a.pre < b.pre:
		return -1
	default:
		return 1
	}
}

// selectUpdateAsset picks the best asset for goos/goarch:
// per-platform archive, then raw binary, then the all-platforms
// zip. kind is "tar.gz", "zip", "raw" or "binaries-zip".
func selectUpdateAsset(assets []ghAsset, tag, goos, goarch string) (ghAsset, string, error) {
	byName := map[string]ghAsset{}
	var names []string
	for _, a := range assets {
		byName[a.Name] = a
		names = append(names, a.Name)
	}
	archive := fmt.Sprintf("lightllama_%s_%s_%s.tar.gz", tag, goos, goarch)
	kind := "tar.gz"
	if goos == "windows" {
		archive = fmt.Sprintf("lightllama_%s_%s_%s.zip", tag, goos, goarch)
		kind = "zip"
	}
	if a, ok := byName[archive]; ok {
		return a, kind, nil
	}
	raw := fmt.Sprintf("lightllama-%s-%s", goos, goarch)
	if goos == "windows" {
		raw += ".exe"
	}
	if a, ok := byName[raw]; ok {
		return a, "raw", nil
	}
	if a, ok := byName["lightllama-binaries.zip"]; ok {
		return a, "binaries-zip", nil
	}
	return ghAsset{}, "", fmt.Errorf("update: release %s has no asset for %s/%s (looked for %s, %s, lightllama-binaries.zip; available: %s)\nBuild from source instead:\n  git clone https://github.com/%s.git && cd lightllama && make build && ./lightllama doctor",
		tag, goos, goarch, archive, raw, strings.Join(names, ", "), updateRepo)
}

func (u *updater) fetchRelease(ctx context.Context, version string) (*ghRelease, error) {
	path := "/releases/latest"
	if version != "" {
		path = "/releases/tags/" + url.PathEscape(version)
	}
	body, status, err := u.get(ctx, u.apiBase+path, updateMaxMetaBytes)
	if err != nil {
		return nil, fmt.Errorf("update: cannot reach GitHub (%s): %w\nCheck your connection, or install manually:\n  curl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh", u.apiBase, err, updateRepo)
	}
	switch status {
	case http.StatusOK:
	case http.StatusNotFound:
		if version != "" {
			return nil, fmt.Errorf("update: no GitHub Release %s exists for %s (yet). See https://github.com/%s/releases — or install the local zip / build from source:\n  LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip sh install.sh\n  git clone https://github.com/%s.git && cd lightllama && make build", version, updateRepo, updateRepo, updateRepo)
		}
		return nil, errNoRelease
	case http.StatusForbidden, http.StatusTooManyRequests:
		return nil, fmt.Errorf("update: GitHub API rate limit / forbidden (HTTP %d); wait and retry, or download manually from https://github.com/%s/releases", status, updateRepo)
	default:
		return nil, fmt.Errorf("update: GitHub API returned HTTP %d for %s%s", status, u.apiBase, path)
	}
	var rel ghRelease
	if err := json.Unmarshal(body, &rel); err != nil {
		return nil, fmt.Errorf("update: cannot parse GitHub release metadata: %w", err)
	}
	return &rel, nil
}

// get fetches url with redirect + host validation and a size cap.
func (u *updater) get(ctx context.Context, rawURL string, maxBytes int64) ([]byte, int, error) {
	return u.getWithProgress(ctx, rawURL, maxBytes, nil)
}

// getWithProgress is get plus a byte-progress callback
// (done, total; total = ContentLength, <=0 when the server does
// not declare one) for the download bar. Same validation and cap.
func (u *updater) getWithProgress(ctx context.Context, rawURL string, maxBytes int64, onProgress func(done, total int64)) ([]byte, int, error) {
	if err := u.validateURL(rawURL); err != nil {
		return nil, 0, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "lightllama/"+buildVersion())
	client := *u.client
	client.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		if len(via) >= 5 {
			return fmt.Errorf("too many redirects")
		}
		return u.validateURL(r.URL.String())
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	var body []byte
	if onProgress == nil {
		body, err = io.ReadAll(io.LimitReader(resp.Body, maxBytes+1))
	} else {
		var buf bytes.Buffer
		var done int64
		chunk := make([]byte, 64<<10)
		limited := io.LimitReader(resp.Body, maxBytes+1)
		for {
			n, rerr := limited.Read(chunk)
			if n > 0 {
				buf.Write(chunk[:n])
				done += int64(n)
				onProgress(done, resp.ContentLength)
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				err = rerr
				break
			}
		}
		body = buf.Bytes()
	}
	if err != nil {
		return nil, resp.StatusCode, err
	}
	if int64(len(body)) > maxBytes {
		return nil, resp.StatusCode, fmt.Errorf("response from %s exceeds %d bytes; refusing", rawURL, maxBytes)
	}
	return body, resp.StatusCode, nil
}

// validateURL allows HTTPS to GitHub hosts only. The one
// exception is a loopback API base (tests / local mirror), where
// plain HTTP to that same loopback host is allowed.
//
// Allowed hosts are exact names, never a *.github.com wildcard:
// github.com and api.github.com (release metadata/assets),
// *.githubusercontent.com (asset redirect targets), and
// codeload.github.com (the main-channel source tarball). A
// subdomain of codeload.github.com, or codeload.github.com as a
// subdomain of some other domain, is refused. Every redirect hop
// is re-validated through this same function (see get), so a
// redirect may land on codeload.github.com but cannot leave the
// allowlist or downgrade to HTTP.
func (u *updater) validateURL(rawURL string) error {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return fmt.Errorf("invalid URL %q: %w", rawURL, err)
	}
	// Hostnames are case-insensitive; compare in lower case so
	// CODELOAD.GITHUB.COM is the same exact host, not a bypass
	// or a spurious refusal.
	host := strings.ToLower(parsed.Hostname())
	if u.apiIsLoopback() {
		if (parsed.Scheme == "http" || parsed.Scheme == "https") && isLoopbackHost(host) {
			return nil
		}
		return fmt.Errorf("refusing non-loopback URL %q while the update API base is loopback", rawURL)
	}
	if parsed.Scheme != "https" {
		return fmt.Errorf("refusing non-HTTPS update URL %q", rawURL)
	}
	// No embedded credentials and no non-standard port: neither
	// is ever needed for a GitHub download, and both are classic
	// ways to make a URL look like an allowed host while going
	// somewhere else (https://codeload.github.com@evil.example/,
	// https://codeload.github.com:8443/).
	if parsed.User != nil {
		return fmt.Errorf("refusing update URL with embedded credentials %q", rawURL)
	}
	if port := parsed.Port(); port != "" && port != "443" {
		return fmt.Errorf("refusing update URL with non-HTTPS port %q", rawURL)
	}
	if host == "github.com" || host == "api.github.com" ||
		host == "codeload.github.com" ||
		host == "objects.githubusercontent.com" ||
		strings.HasSuffix(host, ".githubusercontent.com") {
		return nil
	}
	return fmt.Errorf("refusing update URL on unexpected host %q (want github.com / api.github.com / codeload.github.com / *.githubusercontent.com)", host)
}

func (u *updater) apiIsLoopback() bool {
	parsed, err := url.Parse(u.apiBase)
	return err == nil && isLoopbackHost(parsed.Hostname())
}

func isLoopbackHost(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// install downloads, verifies and atomically installs the asset.
func (u *updater) install(ctx context.Context, rel *ghRelease, asset ghAsset, kind, tag string) error {
	// checksums.txt is required: no checksums, no update.
	var sumsAsset *ghAsset
	for i := range rel.Assets {
		if rel.Assets[i].Name == "checksums.txt" {
			sumsAsset = &rel.Assets[i]
			break
		}
	}
	if sumsAsset == nil {
		return fmt.Errorf("update: release %s has no checksums.txt asset; refusing an unverifiable update (fail-closed). Download manually from https://github.com/%s/releases and verify sha256 yourself, or build from source", tag, updateRepo)
	}
	sumsBody, status, err := u.get(ctx, sumsAsset.BrowserDownloadURL, updateMaxMetaBytes)
	if err != nil || status != http.StatusOK {
		return fmt.Errorf("update: cannot download checksums.txt (HTTP %d): %v; refusing unverified update", status, err)
	}
	want, err := checksumFor(sumsBody, asset.Name)
	if err != nil {
		return fmt.Errorf("update: %w; refusing unverified update", err)
	}
	if d := strings.TrimPrefix(asset.Digest, "sha256:"); asset.Digest != "" && !strings.EqualFold(d, want) {
		return fmt.Errorf("update: GitHub asset digest %s disagrees with checksums.txt entry %s for %s; refusing", asset.Digest, want, asset.Name)
	}
	fmt.Fprintf(u.out, "downloading %s ...\n", asset.Name)
	prog := startDownloadProgress(u.out, "downloading "+asset.Name)
	data, status, err := u.getWithProgress(ctx, asset.BrowserDownloadURL, updateMaxAssetBytes, prog.report)
	prog.Stop()
	if err != nil || status != http.StatusOK {
		return fmt.Errorf("update: download of %s failed (HTTP %d): %v; current binary untouched", asset.Name, status, err)
	}
	fmt.Fprintf(u.out, "✓ downloaded %s (%s) %s 100%%\n", asset.Name, formatBytes(int64(len(data))), progressBar(1, 20, 0))
	got := sha256Hex(data)
	if !strings.EqualFold(got, want) {
		return fmt.Errorf("update: SHA-256 mismatch for %s (checksums.txt: %s, downloaded: %s); refusing to install, current binary untouched", asset.Name, want, got)
	}
	fmt.Fprintf(u.out, "✓ checksum OK: %s (SHA-256 verified)\n", asset.Name)

	binary, err := extractUpdateBinary(data, kind, u.goos, u.goarch)
	if err != nil {
		return fmt.Errorf("update: %w; current binary untouched", err)
	}
	if err := checkBinaryMagic(binary, u.goos); err != nil {
		return fmt.Errorf("update: %w; current binary untouched", err)
	}
	return u.replaceExecutable(binary, tag)
}

// checksumFor finds "<sha256>  [*]<name>" in checksums.txt body.
func checksumFor(body []byte, name string) (string, error) {
	for _, line := range strings.Split(string(body), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 {
			continue
		}
		if strings.TrimPrefix(fields[1], "*") == name {
			sum := strings.ToLower(fields[0])
			if len(sum) != 64 {
				return "", fmt.Errorf("checksums.txt entry for %s is not a SHA-256 hex digest", name)
			}
			if _, err := hex.DecodeString(sum); err != nil {
				return "", fmt.Errorf("checksums.txt entry for %s is not hex", name)
			}
			return sum, nil
		}
	}
	return "", fmt.Errorf("%s is not listed in checksums.txt", name)
}

// extractUpdateBinary pulls the single lightllama binary out of
// the verified asset. Archive entries other than the expected
// binary name are ignored; path traversal is impossible because
// nothing is written to disk here and only an exact basename
// match is accepted.
func extractUpdateBinary(data []byte, kind, goos, goarch string) ([]byte, error) {
	wantName := "lightllama"
	if goos == "windows" {
		wantName = "lightllama.exe"
	}
	switch kind {
	case "raw":
		return data, nil
	case "tar.gz":
		gz, err := gzip.NewReader(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("asset is not a valid .tar.gz: %w", err)
		}
		tr := tar.NewReader(gz)
		for {
			hdr, err := tr.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				return nil, fmt.Errorf("reading .tar.gz: %w", err)
			}
			if hdr.Typeflag != tar.TypeReg && hdr.Typeflag != 0 {
				continue
			}
			if filepath.Base(hdr.Name) != wantName || strings.Contains(hdr.Name, "..") {
				continue
			}
			return readCapped(tr, updateMaxBinaryBytes, wantName)
		}
		return nil, fmt.Errorf("archive does not contain %s", wantName)
	case "zip", "binaries-zip":
		zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			return nil, fmt.Errorf("asset is not a valid .zip: %w", err)
		}
		if kind == "binaries-zip" {
			// The all-platforms zip carries its own checksums.txt
			// for the raw binaries inside; verify the inner binary
			// against it too (the outer zip was already verified
			// against the release checksums.txt).
			rawName := fmt.Sprintf("lightllama-%s-%s", goos, goarch)
			if goos == "windows" {
				rawName += ".exe"
			}
			inner, err := zipEntry(zr, rawName)
			if err != nil {
				return nil, err
			}
			sums, err := zipEntry(zr, "checksums.txt")
			if err != nil {
				return nil, fmt.Errorf("lightllama-binaries.zip has no inner checksums.txt; refusing unverifiable fallback")
			}
			want, err := checksumFor(sums, rawName)
			if err != nil {
				return nil, fmt.Errorf("inner checksums: %w; refusing unverifiable fallback", err)
			}
			if got := sha256Hex(inner); !strings.EqualFold(got, want) {
				return nil, fmt.Errorf("inner SHA-256 mismatch for %s in lightllama-binaries.zip; refusing", rawName)
			}
			return inner, nil
		}
		return zipEntry(zr, wantName)
	default:
		return nil, fmt.Errorf("unknown asset kind %q", kind)
	}
}

func zipEntry(zr *zip.Reader, wantName string) ([]byte, error) {
	for _, f := range zr.File {
		if filepath.Base(f.Name) != wantName || strings.Contains(f.Name, "..") {
			continue
		}
		if f.FileInfo().IsDir() {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return nil, err
		}
		defer rc.Close()
		return readCapped(rc, updateMaxBinaryBytes, wantName)
	}
	return nil, fmt.Errorf("archive does not contain %s", wantName)
}

func readCapped(r io.Reader, max int64, what string) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, max+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > max {
		return nil, fmt.Errorf("%s exceeds %d bytes; refusing", what, max)
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("%s is empty; refusing", what)
	}
	return data, nil
}

// checkBinaryMagic is a cheap wrong-platform guard. It is not a
// substitute for the checksum; it stops a mislabelled asset
// (e.g. a linux binary in the darwin archive) from bricking the
// install.
func checkBinaryMagic(binary []byte, goos string) error {
	if len(binary) < 4 {
		return fmt.Errorf("downloaded binary is only %d bytes", len(binary))
	}
	switch goos {
	case "linux":
		if !bytes.Equal(binary[:4], []byte{0x7f, 'E', 'L', 'F'}) {
			return fmt.Errorf("downloaded binary is not an ELF executable (wrong platform asset?)")
		}
	case "darwin":
		magics := [][]byte{
			{0xfe, 0xed, 0xfa, 0xce}, {0xce, 0xfa, 0xed, 0xfe}, // Mach-O 32
			{0xfe, 0xed, 0xfa, 0xcf}, {0xcf, 0xfa, 0xed, 0xfe}, // Mach-O 64
			{0xca, 0xfe, 0xba, 0xbe}, {0xbe, 0xba, 0xfe, 0xca}, // fat
		}
		for _, m := range magics {
			if bytes.Equal(binary[:4], m) {
				return nil
			}
		}
		return fmt.Errorf("downloaded binary is not a Mach-O executable (wrong platform asset?)")
	case "windows":
		if !bytes.Equal(binary[:2], []byte{'M', 'Z'}) {
			return fmt.Errorf("downloaded binary is not a Windows PE executable (wrong platform asset?)")
		}
	}
	return nil
}

// replaceExecutable atomically swaps the current executable for
// binary, keeping the old one as <exe>.bak. On any failure the
// original is restored (or never moved).
func (u *updater) replaceExecutable(binary []byte, tag string) error {
	dir := filepath.Dir(u.exePath)
	mode := os.FileMode(0o755)
	if st, err := os.Stat(u.exePath); err == nil {
		mode = st.Mode().Perm()
		if mode&0o100 == 0 {
			mode |= 0o755
		}
	}
	tmp, err := os.CreateTemp(dir, ".lightllama-update-*")
	if err != nil {
		return fmt.Errorf("update: cannot write in %s (%w). Reinstall to a writable dir, e.g.:\n  curl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh   (installs to ~/.local/bin)\nor re-run with sufficient permissions for %s", dir, err, updateRepo, u.exePath)
	}
	tmpName := tmp.Name()
	cleanup := func() { os.Remove(tmpName) }
	if _, err := tmp.Write(binary); err != nil {
		tmp.Close()
		cleanup()
		return fmt.Errorf("update: writing new binary: %w; current binary untouched", err)
	}
	if err := tmp.Chmod(mode); err != nil {
		tmp.Close()
		cleanup()
		return fmt.Errorf("update: chmod new binary: %w; current binary untouched", err)
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		cleanup()
		return fmt.Errorf("update: sync new binary: %w; current binary untouched", err)
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return fmt.Errorf("update: closing new binary: %w; current binary untouched", err)
	}

	backup := u.exePath + ".bak"
	hadOld := true
	if _, err := os.Stat(u.exePath); os.IsNotExist(err) {
		hadOld = false
	}
	if hadOld {
		// Rename (not copy) the old binary aside: this also works
		// on Windows, where a running .exe cannot be overwritten
		// but can be renamed.
		os.Remove(backup) // stale backup from an earlier update
		if err := os.Rename(u.exePath, backup); err != nil {
			cleanup()
			return fmt.Errorf("update: cannot move current binary aside (%w); nothing changed", err)
		}
	}
	if err := os.Rename(tmpName, u.exePath); err != nil {
		if hadOld {
			if rbErr := os.Rename(backup, u.exePath); rbErr != nil {
				return fmt.Errorf("update: install rename failed (%w) AND rollback failed (%v); your previous binary is at %s — rename it back manually", err, rbErr, backup)
			}
		}
		cleanup()
		return fmt.Errorf("update: install rename failed (%w); previous binary restored", err)
	}
	syncDir(dir)
	fmt.Fprintf(u.out, "✓ updated: %s -> %s (%s)\n", u.current, tag, u.exePath)
	fmt.Fprintf(u.out, "new version: %s (takes effect on next run)\n", tag)
	if hadOld {
		fmt.Fprintf(u.out, "previous binary kept at %s (rollback: mv %s %s)\n", backup, backup, u.exePath)
	}
	fmt.Fprintf(u.out, "verify with: %s version && %s doctor\n", u.exePath, u.exePath)
	return nil
}

// syncDir best-effort fsyncs a directory so the rename survives
// a crash; unsupported on some platforms, hence ignored errors.
func syncDir(dir string) {
	if d, err := os.Open(dir); err == nil {
		_ = d.Sync()
		d.Close()
	}
}

// updateFromMain is the no-Release bootstrap: download the main
// branch source tarball from GitHub (HTTPS, GitHub hosts only,
// size-capped, traversal-safe extraction), build it with the
// local Go toolchain, magic-check and atomically replace the
// current executable. This is what makes `lightllama update`
// work before the first Release exists — and what an old binary
// without the update command gets via install.sh (same route).
// Update policy is kept pure for tests on non-Mac hosts. On an M1,
// prefer a source build when Go is installed (release assets are still
// portable CPU-only). Explicit release/version always retain old behavior.
func updatePrefersMain(opts updateOptions, goos, goarch string, hasGo, compiledMetal bool) bool {
	if opts.channel == "main" || opts.build != "" {
		return true
	}
	return goos == "darwin" && goarch == "arm64" && opts.channel != "release" &&
		opts.version == "" && (hasGo || compiledMetal)
}

// A requested Metal build never falls back to CPU on an SDK/build error.
// Auto may select CPU only when the SDK is absent and the installed
// executable did not already provide Metal. Explicit CPU always wins.
func updateBuildMode(requested, goos, goarch string, sdkReady, compiledMetal bool) (string, error) {
	apple := goos == "darwin" && goarch == "arm64"
	if requested == "cpu" || (!apple && requested != "metal") {
		return "cpu", nil
	}
	if !apple {
		return "", fmt.Errorf("Metal build requires native Apple Silicon (darwin/arm64)")
	}
	if sdkReady {
		return "metal", nil
	}
	if requested == "metal" || compiledMetal {
		return "", fmt.Errorf("Metal build needs the macOS SDK and clang; run xcode-select --install, then retry (current binary untouched)")
	}
	return "cpu", nil
}

func updateMetalSDKReady(ctx context.Context) bool {
	probe, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if exec.CommandContext(probe, "xcode-select", "-p").Run() != nil {
		return false
	}
	return exec.CommandContext(probe, "xcrun", "--sdk", "macosx", "--find", "clang").Run() == nil &&
		exec.CommandContext(probe, "xcrun", "--sdk", "macosx", "--show-sdk-path").Run() == nil
}

// Go's environment is pinned to the target architecture. The build tag
// is only enabled when CGO is on, keeping other targets portable.
func updateBuildCommand(mode, goos, goarch, out string) (args, env []string) {
	args = []string{"build", "-trimpath", "-ldflags=-s -w"}
	cgo := "0"
	if mode == "metal" {
		cgo = "1"
		args = append(args, "-tags=lightllama_metal")
	}
	args = append(args, "-o", out, "./cmd/lightllama")
	env = []string{"GOOS="+goos, "GOARCH="+goarch, "CGO_ENABLED="+cgo, "GOFLAGS=-mod=mod"}
	return args, env
}

func (u *updater) updateFromMain(ctx context.Context, opts updateOptions) error {
	goBin, err := exec.LookPath("go")
	sdkReady := false
	if u.goos == "darwin" && u.goarch == "arm64" && opts.build != "cpu" {
		sdkReady = updateMetalSDKReady(ctx)
	}
	mode, modeErr := updateBuildMode(opts.build, u.goos, u.goarch, sdkReady, u.compiledMetal)
	if opts.check {
		fmt.Fprintf(u.out, "current: %s (%s/%s)\n", u.current, u.goos, u.goarch)
		if err != nil {
			fmt.Fprintln(u.out, "main channel: Go toolchain not found; install Go 1.23+ or use the prebuilt zip route (install.sh with LIGHTLLAMA_ZIP)")
			return nil
		}
		if modeErr != nil {
			fmt.Fprintf(u.out, "main channel: %v\n", modeErr)
			return nil
		}
		fmt.Fprintf(u.out, "main channel available: `lightllama update --channel main` builds latest main (%s) with %s and replaces %s (.bak kept)\n", mode, goBin, u.exePath)
		if u.goos == "darwin" && u.goarch == "arm64" && mode == "cpu" && opts.build != "cpu" {
			fmt.Fprintln(u.out, "Metal SDK not available; install Xcode Command Line Tools with xcode-select --install")
		}
		return nil
	}
	if err != nil {
		return fmt.Errorf("update: no Release published and no Go toolchain found for the main channel; install Go 1.23+ and retry, or use the prebuilt zip:\n  curl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh", updateRepo)
	}
	if modeErr != nil {
		return modeErr
	}
	if u.goos == "darwin" && u.goarch == "arm64" && mode == "cpu" && opts.build != "cpu" {
		fmt.Fprintln(u.out, "Metal SDK unavailable: building CPU-only. Install Xcode Command Line Tools and retry with --build metal for GPU support.")
	}
	fmt.Fprintf(u.out, "main source build: %s (%s/%s)\n", mode, u.goos, u.goarch)
	srcURL := os.Getenv("LIGHTLLAMA_UPDATE_MAIN_URL")
	if srcURL == "" {
		srcURL = updateMainTarballURL
	}
	fmt.Fprintf(u.out, "current: %s (%s/%s)\n", u.current, u.goos, u.goarch)
	fmt.Fprintf(u.out, "downloading main source tarball ...\n")
	prog := startDownloadProgress(u.out, "downloading main source")
	data, status, err := u.getWithProgress(ctx, srcURL, 64<<20, prog.report)
	prog.Stop()
	if err != nil || status != http.StatusOK {
		return fmt.Errorf("update: main source download failed (HTTP %d): %v; current binary untouched", status, err)
	}
	fmt.Fprintf(u.out, "✓ downloaded main source (%s)\n", formatBytes(int64(len(data))))
	tmp, err := os.MkdirTemp("", "lightllama-main-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	root, err := extractSourceTarGz(data, tmp)
	if err != nil {
		return fmt.Errorf("update: %w; current binary untouched", err)
	}
	out := filepath.Join(tmp, "lightllama-new")
	if u.goos == "windows" {
		out += ".exe"
	}
	buildCtx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	args, env := updateBuildCommand(mode, u.goos, u.goarch, out)
	cmd := exec.CommandContext(buildCtx, goBin, args...)
	cmd.Dir = root
	cmd.Env = append(os.Environ(), env...)
	buildStart := time.Now()
	buildLive := startLiveStatus(u.out, 200*time.Millisecond, func(tick int) string {
		return fmt.Sprintf("%s building main %s elapsed %s", spinner(tick), progressBar(-1, 20, tick), formatElapsed(time.Since(buildStart)))
	})
	b, buildErr := cmd.CombinedOutput()
	buildLive.Stop()
	if buildErr != nil {
		err := buildErr
		return fmt.Errorf("update: building main failed: %v\n%s\ncurrent binary untouched", err, tailLines(string(b), 20))
	}
	binary, err := os.ReadFile(out)
	if err != nil {
		return err
	}
	if err := checkBinaryMagic(binary, u.goos); err != nil {
		return fmt.Errorf("update: %w; current binary untouched", err)
	}
	return u.replaceExecutable(binary, "main ("+mode+")")
}

func tailLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

// extractSourceTarGz extracts a GitHub source tarball under dest,
// stripping the single top-level directory, refusing absolute or
// traversing paths, links and oversized entries. Returns the
// extracted root (the dir containing go.mod).
func extractSourceTarGz(data []byte, dest string) (string, error) {
	gz, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return "", fmt.Errorf("main source is not a valid .tar.gz: %w", err)
	}
	tr := tar.NewReader(gz)
	var total int64
	root := ""
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", fmt.Errorf("reading main source tarball: %w", err)
		}
		name := filepath.ToSlash(hdr.Name)
		parts := strings.SplitN(name, "/", 2)
		if len(parts) < 2 || parts[1] == "" {
			continue // top-level dir entry itself
		}
		rel := parts[1]
		if filepath.IsAbs(rel) || strings.Contains(rel, "..") {
			return "", fmt.Errorf("refusing traversing path %q in source tarball", hdr.Name)
		}
		target := filepath.Join(dest, filepath.FromSlash(rel))
		if !strings.HasPrefix(target, filepath.Clean(dest)+string(os.PathSeparator)) {
			return "", fmt.Errorf("refusing path %q outside extraction dir", hdr.Name)
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return "", err
			}
		case tar.TypeReg, 0:
			if hdr.Size < 0 || hdr.Size > 64<<20 {
				return "", fmt.Errorf("refusing oversized file %q in source tarball", hdr.Name)
			}
			total += hdr.Size
			if total > 256<<20 {
				return "", fmt.Errorf("source tarball expands beyond 256 MiB; refusing")
			}
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return "", err
			}
			f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
			if err != nil {
				return "", err
			}
			if _, err := io.Copy(f, io.LimitReader(tr, hdr.Size)); err != nil {
				f.Close()
				return "", err
			}
			f.Close()
			if rel == "go.mod" {
				root = dest
			}
		default:
			// Links and devices are never needed to build; skip.
			continue
		}
	}
	if root == "" {
		return "", fmt.Errorf("main source tarball has no go.mod at its root; refusing")
	}
	return root, nil
}
