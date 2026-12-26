package main

// Honest version reporting.
//
// `version` is a link-time stamp, set ONLY by the release build
// (Makefile `release`: -X main.version=<release>). A plain
// `go build` / `make build` from a working tree leaves it empty
// and buildVersion reports "dev" (plus the VCS revision and a
// -dirty marker when the toolchain embedded them), never the
// next release's number: a dev binary claiming "1.9.0" makes bug
// reports, benchmarks and /api/version lie about which code ran,
// and 1.9.0 is not a published release until it is tagged and
// shipped as one.

import (
	"runtime/debug"
	"strings"
	"sync"
)

// version is stamped by the release build only; see above.
var version string

var buildVersionOnce = sync.OnceValue(func() string {
	rev, modified := "", false
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, s := range info.Settings {
			switch s.Key {
			case "vcs.revision":
				rev = s.Value
			case "vcs.modified":
				modified = s.Value == "true"
			}
		}
	}
	return formatBuildVersion(version, rev, modified)
})

// buildVersion is the one version string every surface reports:
// `lightllama version`, doctor, /api/version, system_fingerprint
// and the User-Agent on CDN requests.
func buildVersion() string { return buildVersionOnce() }

func formatBuildVersion(stamp, vcsRevision string, vcsModified bool) string {
	if stamp = strings.TrimSpace(stamp); stamp != "" {
		return stamp
	}
	rev := strings.TrimSpace(vcsRevision)
	if rev == "" {
		return "dev"
	}
	if len(rev) > 7 {
		rev = rev[:7]
	}
	v := "dev+" + rev
	if vcsModified {
		v += "-dirty"
	}
	return v
}
