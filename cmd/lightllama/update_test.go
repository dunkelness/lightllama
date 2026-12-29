package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"testing"
)

// fakeReleaseServer serves a GitHub-Releases-shaped API:
//
//	GET /releases/latest, /releases/tags/<tag>  -> release JSON
//	GET /dl/<asset>                             -> asset bytes
//
// Asset download URLs point back at this loopback server, which
// the updater accepts only because its API base is loopback.
type fakeRelease struct {
	tag     string
	commit  string
	assets  map[string][]byte // name -> bytes
	digests map[string]string // name -> digest field override
	noRel   bool              // 404 for latest
	dlCount atomic.Int64
}

func (f *fakeRelease) server(t *testing.T) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/releases/", func(w http.ResponseWriter, r *http.Request) {
		if f.noRel {
			http.NotFound(w, r)
			return
		}
		var assets []ghAsset
		names := make([]string, 0, len(f.assets))
		for n := range f.assets {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			a := ghAsset{
				Name:               n,
				BrowserDownloadURL: "http://" + r.Host + "/dl/" + n,
				Size:               int64(len(f.assets[n])),
			}
			if d, ok := f.digests[n]; ok {
				a.Digest = d
			}
			assets = append(assets, a)
		}
		rel := ghRelease{TagName: f.tag, TargetCommitish: f.commit, Assets: assets}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(rel)
	})
	mux.HandleFunc("/dl/", func(w http.ResponseWriter, r *http.Request) {
		f.dlCount.Add(1)
		data, ok := f.assets[strings.TrimPrefix(r.URL.Path, "/dl/")]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write(data)
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func fakeELF(payload string) []byte {
	return append([]byte{0x7f, 'E', 'L', 'F'}, []byte(payload)...)
}

func tarGz(t *testing.T, entries map[string][]byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	names := make([]string, 0, len(entries))
	for n := range entries {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		data := entries[n]
		if err := tw.WriteHeader(&tar.Header{Name: n, Mode: 0o755, Size: int64(len(data))}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func zipBytes(t *testing.T, entries map[string][]byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	names := make([]string, 0, len(entries))
	for n := range entries {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		w, err := zw.Create(n)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(entries[n]); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func checksumsFor(assets map[string][]byte) []byte {
	names := make([]string, 0, len(assets))
	for n := range assets {
		names = append(names, n)
	}
	sort.Strings(names)
	var b strings.Builder
	for _, n := range names {
		fmt.Fprintf(&b, "%s  %s\n", sha256Hex(assets[n]), n)
	}
	return []byte(b.String())
}

// releaseWithArchive builds a v2.0.0 linux/amd64 release whose
// tar.gz contains newBinary, with correct checksums.
func releaseWithArchive(t *testing.T, newBinary []byte) *fakeRelease {
	t.Helper()
	archive := tarGz(t, map[string][]byte{
		"lightllama": newBinary,
		"LICENSE":    []byte("MIT"),
		"README.md":  []byte("readme"),
	})
	assets := map[string][]byte{"lightllama_v2.0.0_linux_amd64.tar.gz": archive}
	assets["checksums.txt"] = checksumsFor(assets)
	return &fakeRelease{tag: "v2.0.0", assets: assets}
}

func testUpdater(srv *httptest.Server, exe, current string, out *bytes.Buffer) *updater {
	return &updater{
		apiBase: srv.URL,
		client:  srv.Client(),
		current: current,
		goos:    "linux",
		goarch:  "amd64",
		exePath: exe,
		out:     out,
	}
}

func writeExe(t *testing.T, content []byte) string {
	t.Helper()
	exe := filepath.Join(t.TempDir(), "lightllama")
	if err := os.WriteFile(exe, content, 0o755); err != nil {
		t.Fatal(err)
	}
	return exe
}

func dirEntries(t *testing.T, dir string) []string {
	t.Helper()
	ents, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range ents {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	return names
}

func TestUpdateCheckWritesNothing(t *testing.T) {
	rel := releaseWithArchive(t, fakeELF("new-binary"))
	srv := rel.server(t)
	old := fakeELF("old-binary")
	exe := writeExe(t, old)
	var out bytes.Buffer
	u := testUpdater(srv, exe, "1.9.0", &out)
	if err := u.run(context.Background(), updateOptions{check: true}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"LightLlama update", "current:", "available:", "↑ update available"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("check output missing %q:\n%s", want, out.String())
		}
	}
	if got, _ := os.ReadFile(exe); !bytes.Equal(got, old) {
		t.Errorf("--check modified the executable")
	}
	if ents := dirEntries(t, filepath.Dir(exe)); len(ents) != 1 || ents[0] != "lightllama" {
		t.Errorf("--check created files: %v", ents)
	}
	if rel.dlCount.Load() != 0 {
		t.Errorf("--check downloaded %d assets, want 0", rel.dlCount.Load())
	}
}

func TestUpdateInstallsVerifiedArchiveWithBackup(t *testing.T) {
	newBin := fakeELF("new-binary-v2")
	rel := releaseWithArchive(t, newBin)
	srv := rel.server(t)
	old := fakeELF("old-binary-v1")
	exe := writeExe(t, old)
	var out bytes.Buffer
	u := testUpdater(srv, exe, "1.9.0", &out)
	if err := u.run(context.Background(), updateOptions{}); err != nil {
		t.Fatalf("update: %v\n%s", err, out.String())
	}
	if got, _ := os.ReadFile(exe); !bytes.Equal(got, newBin) {
		t.Errorf("exe not replaced: %q", got)
	}
	if got, err := os.ReadFile(exe + ".bak"); err != nil || !bytes.Equal(got, old) {
		t.Errorf("backup = %q, err %v; want old binary", got, err)
	}
	if st, _ := os.Stat(exe); st.Mode().Perm()&0o100 == 0 {
		t.Errorf("new exe not executable: %v", st.Mode())
	}
	for _, name := range dirEntries(t, filepath.Dir(exe)) {
		if strings.HasPrefix(name, ".lightllama-update-") {
			t.Errorf("temp file left behind: %s", name)
		}
	}
	for _, want := range []string{"current:", "available: v2.0.0", "✓ downloaded", "100%",
		"✓ checksum OK", "✓ updated: 1.9.0 -> v2.0.0", "new version: v2.0.0"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("update output missing %q:\n%s", want, out.String())
		}
	}
	if strings.Contains(out.String(), "\r") {
		t.Errorf("update to a pipe must not contain CR status spam:\n%q", out.String())
	}
}

func TestUpdateBadChecksumFailsClosed(t *testing.T) {
	rel := releaseWithArchive(t, fakeELF("new-binary"))
	// Corrupt the asset after checksums were computed.
	rel.assets["lightllama_v2.0.0_linux_amd64.tar.gz"] = append(rel.assets["lightllama_v2.0.0_linux_amd64.tar.gz"], 0x00)
	srv := rel.server(t)
	old := fakeELF("old-binary")
	exe := writeExe(t, old)
	var out bytes.Buffer
	u := testUpdater(srv, exe, "1.9.0", &out)
	err := u.run(context.Background(), updateOptions{})
	if err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Fatalf("want SHA-256 mismatch error, got %v", err)
	}
	if got, _ := os.ReadFile(exe); !bytes.Equal(got, old) {
		t.Errorf("exe modified despite bad checksum")
	}
	if ents := dirEntries(t, filepath.Dir(exe)); len(ents) != 1 {
		t.Errorf("files left behind after failed update: %v", ents)
	}
}

func TestUpdateMissingChecksumsFailsClosed(t *testing.T) {
	archive := tarGz(t, map[string][]byte{"lightllama": fakeELF("new")})
	rel := &fakeRelease{tag: "v2.0.0", assets: map[string][]byte{
		"lightllama_v2.0.0_linux_amd64.tar.gz": archive,
	}}
	srv := rel.server(t)
	exe := writeExe(t, fakeELF("old"))
	var out bytes.Buffer
	err := testUpdater(srv, exe, "1.9.0", &out).run(context.Background(), updateOptions{})
	if err == nil || !strings.Contains(err.Error(), "no checksums.txt") {
		t.Fatalf("want missing-checksums refusal, got %v", err)
	}
}

func TestUpdateChecksumEntryMissingFailsClosed(t *testing.T) {
	archive := tarGz(t, map[string][]byte{"lightllama": fakeELF("new")})
	assets := map[string][]byte{"lightllama_v2.0.0_linux_amd64.tar.gz": archive}
	assets["checksums.txt"] = []byte(sha256Hex([]byte("x")) + "  some-other-file\n")
	rel := &fakeRelease{tag: "v2.0.0", assets: assets}
	srv := rel.server(t)
	exe := writeExe(t, fakeELF("old"))
	var out bytes.Buffer
	err := testUpdater(srv, exe, "1.9.0", &out).run(context.Background(), updateOptions{})
	if err == nil || !strings.Contains(err.Error(), "not listed in checksums.txt") {
		t.Fatalf("want not-listed refusal, got %v", err)
	}
}

func TestUpdateWrongPlatformMagicRefused(t *testing.T) {
	// Checksums are correct, but the archive holds a PE binary
	// mislabelled as linux: must not replace the exe.
	rel := releaseWithArchive(t, []byte("MZ-not-an-elf-binary"))
	srv := rel.server(t)
	old := fakeELF("old")
	exe := writeExe(t, old)
	var out bytes.Buffer
	err := testUpdater(srv, exe, "1.9.0", &out).run(context.Background(), updateOptions{})
	if err == nil || !strings.Contains(err.Error(), "not an ELF") {
		t.Fatalf("want ELF refusal, got %v", err)
	}
	if got, _ := os.ReadFile(exe); !bytes.Equal(got, old) {
		t.Errorf("exe modified despite wrong-platform binary")
	}
}

func TestUpdateNoReleaseYet(t *testing.T) {
	rel := &fakeRelease{noRel: true, assets: map[string][]byte{}}
	srv := rel.server(t)
	exe := writeExe(t, fakeELF("old"))
	var out bytes.Buffer
	// No Release: --check falls back to reporting the main channel
	// instead of erroring (update must work pre-first-release).
	err := testUpdater(srv, exe, "dev+abc1234", &out).run(context.Background(), updateOptions{check: true})
	if err != nil || !strings.Contains(out.String(), "no GitHub Release published yet") ||
		!strings.Contains(out.String(), "main channel") {
		t.Fatalf("want main-channel fallback report, err=%v out:\n%s", err, out.String())
	}
	// Explicit release channel still errors clearly.
	out.Reset()
	err = testUpdater(srv, exe, "dev+abc1234", &out).run(context.Background(), updateOptions{check: true, channel: "release"})
	if err == nil {
		t.Fatal("release channel with no release: want error")
	}
}

func TestUpdateAlreadyCurrentDownloadsNothing(t *testing.T) {
	rel := releaseWithArchive(t, fakeELF("new"))
	srv := rel.server(t)
	exe := writeExe(t, fakeELF("old"))
	var out bytes.Buffer
	u := testUpdater(srv, exe, "2.0.0", &out)
	if err := u.run(context.Background(), updateOptions{}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"current:", "available:", "✓ already up to date"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("output missing %q:\n%s", want, out.String())
		}
	}
	if rel.dlCount.Load() != 0 {
		t.Errorf("downloaded %d assets while already current", rel.dlCount.Load())
	}
}

func TestUpdateBinariesZipFallbackVerifiesInner(t *testing.T) {
	inner := fakeELF("inner-new")
	innerAssets := map[string][]byte{"lightllama-linux-amd64": inner}
	zipData := zipBytes(t, map[string][]byte{
		"lightllama-linux-amd64":  inner,
		"lightllama-darwin-arm64": []byte{0xcf, 0xfa, 0xed, 0xfe, 1, 2, 3},
		"checksums.txt":           checksumsFor(innerAssets),
		"install.sh":              []byte("#!/bin/sh\n"),
	})
	assets := map[string][]byte{"lightllama-binaries.zip": zipData}
	assets["checksums.txt"] = checksumsFor(assets)
	rel := &fakeRelease{tag: "v2.0.0", assets: assets}
	srv := rel.server(t)
	exe := writeExe(t, fakeELF("old"))
	var out bytes.Buffer
	if err := testUpdater(srv, exe, "1.9.0", &out).run(context.Background(), updateOptions{}); err != nil {
		t.Fatalf("binaries-zip fallback: %v\n%s", err, out.String())
	}
	if got, _ := os.ReadFile(exe); !bytes.Equal(got, inner) {
		t.Errorf("exe = %q, want inner binary", got)
	}

	// Tampered inner binary (outer zip re-checksummed, inner
	// checksums stale) must be refused.
	badZip := zipBytes(t, map[string][]byte{
		"lightllama-linux-amd64": fakeELF("tampered"),
		"checksums.txt":          checksumsFor(innerAssets),
	})
	badAssets := map[string][]byte{"lightllama-binaries.zip": badZip}
	badAssets["checksums.txt"] = checksumsFor(badAssets)
	badRel := &fakeRelease{tag: "v2.0.0", assets: badAssets}
	badSrv := badRel.server(t)
	exe2 := writeExe(t, fakeELF("old"))
	out.Reset()
	err := testUpdater(badSrv, exe2, "1.9.0", &out).run(context.Background(), updateOptions{})
	if err == nil || !strings.Contains(err.Error(), "inner SHA-256 mismatch") {
		t.Fatalf("want inner mismatch refusal, got %v", err)
	}
}

func TestSelectUpdateAsset(t *testing.T) {
	mk := func(names ...string) []ghAsset {
		var out []ghAsset
		for _, n := range names {
			out = append(out, ghAsset{Name: n})
		}
		return out
	}
	cases := []struct {
		name       string
		assets     []ghAsset
		goos, arch string
		wantName   string
		wantKind   string
		wantErr    bool
	}{
		{"darwin archive preferred", mk("lightllama_v2.0.0_darwin_arm64.tar.gz", "lightllama-darwin-arm64", "lightllama-binaries.zip"), "darwin", "arm64", "lightllama_v2.0.0_darwin_arm64.tar.gz", "tar.gz", false},
		{"darwin amd64 raw fallback", mk("lightllama-darwin-amd64"), "darwin", "amd64", "lightllama-darwin-amd64", "raw", false},
		{"windows zip", mk("lightllama_v2.0.0_windows_amd64.zip", "lightllama-windows-amd64.exe"), "windows", "amd64", "lightllama_v2.0.0_windows_amd64.zip", "zip", false},
		{"binaries zip last resort", mk("lightllama-binaries.zip", "checksums.txt"), "linux", "arm64", "lightllama-binaries.zip", "binaries-zip", false},
		{"no asset for platform", mk("lightllama_v2.0.0_darwin_arm64.tar.gz", "checksums.txt"), "linux", "amd64", "", "", true},
		{"empty release", nil, "linux", "amd64", "", "", true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a, kind, err := selectUpdateAsset(c.assets, "v2.0.0", c.goos, c.arch)
			if c.wantErr {
				if err == nil {
					t.Fatalf("want error, got %s/%s", a.Name, kind)
				}
				return
			}
			if err != nil || a.Name != c.wantName || kind != c.wantKind {
				t.Fatalf("got %s/%s err=%v, want %s/%s", a.Name, kind, err, c.wantName, c.wantKind)
			}
		})
	}
}

func TestUpdateDecision(t *testing.T) {
	cases := []struct {
		current, latest, commit string
		force                   bool
		want                    bool
	}{
		{"1.9.0", "v2.0.0", "", false, true},
		{"2.0.0", "v2.0.0", "", false, false},
		{"2.0.0", "v2.0.0", "", true, true},
		{"2.1.0", "v2.0.0", "", false, false}, // downgrade refused
		{"2.1.0", "v2.0.0", "", true, true},
		{"1.9.0", "v1.10.0", "", false, true}, // numeric, not lexical
		{"dev", "v2.0.0", "", false, true},
		{"dev+abc1234", "v2.0.0", "abc1234deadbeefcafe", false, false}, // same commit
		{"dev+abc1234-dirty", "v2.0.0", "abc1234deadbeefcafe", false, false},
		{"dev+9999999", "v2.0.0", "abc1234deadbeefcafe", false, true},
		{"1.9.0", "v2.0.0-rc1", "", false, true},
		{"2.0.0-rc1", "v2.0.0", "", false, true},
		{"2.0.0", "v2.0.0-rc1", "", false, false},
		{"1.9.0", "nightly", "", false, false}, // uncomparable tag: no silent install
		{"1.9.0", "nightly", "", true, true},
	}
	for _, c := range cases {
		got, _ := updateDecision(c.current, c.latest, c.commit, c.force)
		if got != c.want {
			t.Errorf("updateDecision(%q,%q,%q,force=%v) = %v, want %v",
				c.current, c.latest, c.commit, c.force, got, c.want)
		}
	}
}

func TestUpdateValidateURL(t *testing.T) {
	prod := &updater{apiBase: updateAPIDefault}
	for _, ok := range []string{
		"https://api.github.com/repos/dunkelness/lightllama/releases/latest",
		"https://github.com/dunkelness/lightllama/releases/download/v2.0.0/x.tar.gz",
		"https://objects.githubusercontent.com/github-production-release-asset/x",
		"https://release-assets.githubusercontent.com/x",
		// Main channel: GitHub serves the branch tarball from
		// codeload.github.com; the exact production URL must pass.
		updateMainTarballURL,
		"https://codeload.github.com/dunkelness/lightllama/tar.gz/refs/heads/main",
		"https://CODELOAD.GITHUB.COM/dunkelness/lightllama/tar.gz/refs/heads/main",
		"https://codeload.github.com:443/dunkelness/lightllama/tar.gz/refs/heads/main",
	} {
		if err := prod.validateURL(ok); err != nil {
			t.Errorf("validateURL(%q) = %v, want ok", ok, err)
		}
	}
	for _, bad := range []string{
		"http://github.com/x",
		"https://evil.example.com/x",
		"https://github.com.evil.example.com/x",
		"file:///etc/passwd",
		// codeload is one exact HTTPS host, not a wildcard:
		"http://codeload.github.com/dunkelness/lightllama/tar.gz/refs/heads/main",
		"https://sub.codeload.github.com/x",
		"https://notcodeload.github.com/x",
		"https://codeload.github.com.evil.example.com/x",
		"https://codeload.github.com@evil.example.com/x",
		"https://user@codeload.github.com/x",
		"https://codeload.github.com:8443/x",
	} {
		if err := prod.validateURL(bad); err == nil {
			t.Errorf("validateURL(%q) = nil, want refusal", bad)
		}
	}
	loop := &updater{apiBase: "http://127.0.0.1:1234"}
	if err := loop.validateURL("http://127.0.0.1:1234/dl/x"); err != nil {
		t.Errorf("loopback validateURL: %v", err)
	}
	if err := loop.validateURL("https://github.com/x"); err == nil {
		t.Errorf("loopback mode must refuse non-loopback URLs")
	}
	if err := loop.validateURL(updateMainTarballURL); err == nil {
		t.Errorf("loopback mode must refuse the codeload main tarball URL")
	}
}

type updateRoundTripFunc func(*http.Request) (*http.Response, error)

func (f updateRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func updateStubResponse(r *http.Request, status int, location, body string) *http.Response {
	h := make(http.Header)
	if location != "" {
		h.Set("Location", location)
	}
	return &http.Response{
		StatusCode:    status,
		Status:        fmt.Sprintf("%d %s", status, http.StatusText(status)),
		Header:        h,
		Body:          io.NopCloser(strings.NewReader(body)),
		ContentLength: int64(len(body)),
		Request:       r,
	}
}

// Redirect hops go through the same allowlist as the initial URL:
// github.com -> codeload.github.com (the main tarball route) is
// followed, anything leaving the allowlist or downgrading to HTTP
// is refused before the redirected request is ever sent.
func TestUpdateGetRedirectHostValidation(t *testing.T) {
	prodWith := func(transport http.RoundTripper) *updater {
		return &updater{apiBase: updateAPIDefault, client: &http.Client{Transport: transport}}
	}

	t.Run("direct codeload main tarball", func(t *testing.T) {
		u := prodWith(updateRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.String() != updateMainTarballURL {
				t.Errorf("request URL = %q, want %q", r.URL, updateMainTarballURL)
			}
			return updateStubResponse(r, http.StatusOK, "", "tarball"), nil
		}))
		body, status, err := u.get(context.Background(), updateMainTarballURL, updateMaxMetaBytes)
		if err != nil || status != http.StatusOK || string(body) != "tarball" {
			t.Fatalf("get(main tarball) = %q, %d, %v", body, status, err)
		}
	})

	t.Run("redirect github to codeload followed", func(t *testing.T) {
		var hosts []string
		u := prodWith(updateRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			hosts = append(hosts, r.URL.Hostname())
			if r.URL.Hostname() == "github.com" {
				return updateStubResponse(r, http.StatusFound, updateMainTarballURL, ""), nil
			}
			return updateStubResponse(r, http.StatusOK, "", "tarball"), nil
		}))
		body, status, err := u.get(context.Background(),
			"https://github.com/dunkelness/lightllama/archive/refs/heads/main.tar.gz", updateMaxMetaBytes)
		if err != nil || status != http.StatusOK || string(body) != "tarball" {
			t.Fatalf("get(redirect to codeload) = %q, %d, %v", body, status, err)
		}
		if got := strings.Join(hosts, ","); got != "github.com,codeload.github.com" {
			t.Errorf("request hosts = %s, want github.com,codeload.github.com", got)
		}
	})

	for _, location := range []string{
		"http://codeload.github.com/dunkelness/lightllama/tar.gz/refs/heads/main", // downgrade
		"https://sub.codeload.github.com/x",
		"https://codeload.github.com.evil.example.com/x",
		"https://codeload.github.com@evil.example.com/x",
		"https://evil.example.com/x",
	} {
		t.Run("redirect refused "+location, func(t *testing.T) {
			requests := 0
			u := prodWith(updateRoundTripFunc(func(r *http.Request) (*http.Response, error) {
				requests++
				return updateStubResponse(r, http.StatusFound, location, ""), nil
			}))
			_, _, err := u.get(context.Background(),
				"https://github.com/dunkelness/lightllama/archive/refs/heads/main.tar.gz", updateMaxMetaBytes)
			if err == nil || !strings.Contains(err.Error(), "refusing") {
				t.Fatalf("get(redirect to %q) err = %v, want refusal", location, err)
			}
			if requests != 1 {
				t.Errorf("redirected request was sent (%d requests); want refusal before sending", requests)
			}
		})
	}
}

func TestParseUpdateArgs(t *testing.T) {
	o, err := parseUpdateArgs([]string{"--check", "--version", "1.9.0"})
	if err != nil || !o.check || o.version != "v1.9.0" {
		t.Fatalf("got %+v err=%v", o, err)
	}
	o, err = parseUpdateArgs([]string{"--force", "--version=v2.0.0"})
	if err != nil || !o.force || o.version != "v2.0.0" {
		t.Fatalf("got %+v err=%v", o, err)
	}
	for _, bad := range [][]string{{"--nope"}, {"--version"}, {"--version", "a/b"}, {"extra"}} {
		if _, err := parseUpdateArgs(bad); err == nil {
			t.Errorf("parseUpdateArgs(%v) = nil error, want usage error", bad)
		}
	}
}

func TestParseUpdateChannel(t *testing.T) {
	for args, want := range map[string]string{
		"--channel main": "main", "--channel=release": "release", "--main": "main", "": "",
	} {
		var a []string
		if args != "" {
			a = strings.Fields(args)
		}
		o, err := parseUpdateArgs(a)
		if err != nil || o.channel != want {
			t.Errorf("parseUpdateArgs(%q) = %+v, %v; want channel %q", args, o, err, want)
		}
	}
	if _, err := parseUpdateArgs([]string{"--channel", "beta"}); err == nil {
		t.Error("invalid channel accepted")
	}
	if _, err := parseUpdateArgs([]string{"--channel", "main", "--version", "v1.9.0"}); err == nil {
		t.Error("main+version accepted")
	}
}

func TestExtractSourceTarGzRejectsTraversal(t *testing.T) {
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, name := range []string{"lightllama-main/go.mod", "lightllama-main/../evil"} {
		body := []byte("module x\n")
		_ = tw.WriteHeader(&tar.Header{Name: name, Mode: 0o644, Size: int64(len(body))})
		_, _ = tw.Write(body)
	}
	tw.Close()
	gz.Close()
	if _, err := extractSourceTarGz(buf.Bytes(), t.TempDir()); err == nil {
		t.Error("traversing source tarball accepted")
	}
}

func TestUpdateBuildBackendOptions(t *testing.T) {
	opts, err := parseUpdateArgs([]string{"--build", "metal", "--with-mlx", "--check"})
	if err != nil || opts.build != "metal" || opts.channel != "main" || !opts.withMLX || !opts.check {
		t.Fatalf("options=%+v err=%v", opts, err)
	}
	for _, args := range [][]string{
		{"--build"}, {"--build=wrong"}, {"--build=metal", "--channel", "release"},
		{"--build", "metal", "--version", "v2.0.0"},
	} {
		if _, err := parseUpdateArgs(args); err == nil {
			t.Fatalf("invalid options accepted: %v", args)
		}
	}
}

func TestUpdateBuildBackendPolicy(t *testing.T) {
	for _, tc := range []struct {
		request, os, arch, want string
		sdk, installedMetal, fail bool
	}{
		{"", "darwin", "arm64", "metal", true, false, false},
		{"auto", "darwin", "arm64", "cpu", false, false, false},
		{"auto", "darwin", "arm64", "", false, true, true},
		{"metal", "darwin", "arm64", "", false, false, true},
		{"cpu", "darwin", "arm64", "cpu", true, true, false},
		{"auto", "linux", "amd64", "cpu", false, false, false},
		{"metal", "linux", "arm64", "", false, false, true},
		{"metal", "darwin", "amd64", "", true, false, true},
	} {
		got, err := updateBuildMode(tc.request, tc.os, tc.arch, tc.sdk, tc.installedMetal)
		if got != tc.want || (err != nil) != tc.fail {
			t.Errorf("%+v => %q, %v", tc, got, err)
		}
	}
	if !updatePrefersMain(updateOptions{}, "darwin", "arm64", true, false) ||
		updatePrefersMain(updateOptions{channel: "release"}, "darwin", "arm64", true, true) ||
		updatePrefersMain(updateOptions{version: "v1.9.0"}, "darwin", "arm64", true, true) ||
		updatePrefersMain(updateOptions{}, "linux", "arm64", true, false) {
		t.Fatal("unexpected automatic source/release selection")
	}
}

func TestUpdateBuildCommand(t *testing.T) {
	for _, mode := range []string{"cpu", "metal"} {
		args, env := updateBuildCommand(mode, "darwin", "arm64", "/tmp/lightllama-new")
		a, e := strings.Join(args, " "), strings.Join(env, " ")
		if !strings.Contains(e, "GOOS=darwin GOARCH=arm64") || !strings.Contains(a, "-o /tmp/lightllama-new ./cmd/lightllama") {
			t.Fatalf("%s: args=%s env=%s", mode, a, e)
		}
		if mode == "metal" {
			if !strings.Contains(a, "-tags=lightllama_metal") || !strings.Contains(e, "CGO_ENABLED=1") {
				t.Fatal("Metal build does not enable cgo and tag")
			}
		} else if strings.Contains(a, "lightllama_metal") || !strings.Contains(e, "CGO_ENABLED=0") {
			t.Fatal("CPU build accidentally enables Metal")
		}
	}
}
