package main

// `lightllama update [--check] [--force] [--version vX.Y.Z]`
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
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const (
	updateRepo       = "dunkelness/lightllama"
	updateAPIDefault = "https://api.github.com/repos/" + updateRepo
	// Generous caps: release archives are a few MB today; the
	// all-platforms zip is tens of MB. Caps stop a hostile or
	// broken endpoint from filling the disk.
	updateMaxAssetBytes  = 512 << 20
	updateMaxBinaryBytes = 512 << 20
	updateMaxMetaBytes   = 4 << 20
)

const updateUsage = `usage: lightllama update [--check] [--force] [--version vX.Y.Z]

Checks the latest GitHub Release of dunkelness/lightllama and,
unless --check is given, downloads the prebuilt binary for this
platform, verifies its SHA-256 against the release checksums.txt
(fail-closed), and atomically replaces the current executable,
keeping the previous one as <exe>.bak for rollback.

  --check          only report whether an update exists; write nothing
  --force          reinstall even if already current, or downgrade
  --version vX.Y.Z update to a specific release tag instead of latest`

type updateOptions struct {
	check   bool
	force   bool
	version string // "" = latest
}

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
		default:
			return o, fmt.Errorf("unknown update argument %q\n%s", a, updateUsage)
		}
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
	apiBase string // e.g. https://api.github.com/repos/dunkelness/lightllama
	client  *http.Client
	current string // buildVersion() form: "1.9.0", "dev", "dev+abc1234[-dirty]"
	goos    string
	goarch  string
	exePath string
	out     io.Writer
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
	return u.run(context.Background(), opts)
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
	rel, err := u.fetchRelease(ctx, opts.version)
	if err != nil {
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
	fmt.Fprintf(u.out, "current: %s (%s/%s)\n", u.current, u.goos, u.goarch)
	fmt.Fprintf(u.out, "latest:  %s", latest)
	if isCommitSHA(rel.TargetCommitish) {
		fmt.Fprintf(u.out, " (commit %s)", shortSHA(rel.TargetCommitish))
	}
	fmt.Fprintln(u.out)
	fmt.Fprintf(u.out, "asset:   %s\n", asset.Name)
	if opts.check {
		if decision {
			fmt.Fprintf(u.out, "update available: %s -> %s. Run `lightllama update` to install it.\n", u.current, latest)
		} else {
			fmt.Fprintf(u.out, "no update: %s\n", reason)
		}
		return nil // --check writes nothing, by construction.
	}
	if !decision {
		fmt.Fprintf(u.out, "already up to date: %s (use --force to reinstall)\n", reason)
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
		return nil, fmt.Errorf("update: no GitHub Release is published for %s yet, so there is nothing to update to. Routes that work today:\n  LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip sh install.sh   (prebuilt zip, no Go)\n  git clone https://github.com/%s.git && cd lightllama && make build && ./lightllama doctor   (source, needs Go 1.23+)", updateRepo, updateRepo)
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
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBytes+1))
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
func (u *updater) validateURL(rawURL string) error {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return fmt.Errorf("invalid URL %q: %w", rawURL, err)
	}
	host := parsed.Hostname()
	if u.apiIsLoopback() {
		if (parsed.Scheme == "http" || parsed.Scheme == "https") && isLoopbackHost(host) {
			return nil
		}
		return fmt.Errorf("refusing non-loopback URL %q while the update API base is loopback", rawURL)
	}
	if parsed.Scheme != "https" {
		return fmt.Errorf("refusing non-HTTPS update URL %q", rawURL)
	}
	if host == "github.com" || host == "api.github.com" ||
		host == "objects.githubusercontent.com" ||
		strings.HasSuffix(host, ".githubusercontent.com") {
		return nil
	}
	return fmt.Errorf("refusing update URL on unexpected host %q (want github.com / *.githubusercontent.com)", host)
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
	data, status, err := u.get(ctx, asset.BrowserDownloadURL, updateMaxAssetBytes)
	if err != nil || status != http.StatusOK {
		return fmt.Errorf("update: download of %s failed (HTTP %d): %v; current binary untouched", asset.Name, status, err)
	}
	got := sha256Hex(data)
	if !strings.EqualFold(got, want) {
		return fmt.Errorf("update: SHA-256 mismatch for %s (checksums.txt: %s, downloaded: %s); refusing to install, current binary untouched", asset.Name, want, got)
	}
	fmt.Fprintf(u.out, "checksum OK: %s\n", asset.Name)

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
	fmt.Fprintf(u.out, "updated: %s -> %s (%s)\n", u.current, tag, u.exePath)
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
