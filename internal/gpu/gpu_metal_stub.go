//go:build lightllama_metal && !(darwin && cgo)

package gpu

// metal was requested at build time but this build cannot link the
// native binding (needs darwin + CGO_ENABLED=1). Registering an
// explicitly unavailable backend keeps doctor/Select honest instead
// of silently dropping the request.

import (
	"fmt"
	"runtime"
)

func init() {
	reason := fmt.Sprintf("built for %s/%s without the native %s binding; rebuild on darwin with CGO_ENABLED=1 -tags lightllama_metal",
		runtime.GOOS, runtime.GOARCH, KindMetal)
	registerCompiled(KindMetal, nativeFactory{
		probe: func() (bool, string) { return false, reason },
		create: func() (runner, error) {
			return nil, fmt.Errorf("%w: %s", ErrNotAvailable, reason)
		},
	})
}
