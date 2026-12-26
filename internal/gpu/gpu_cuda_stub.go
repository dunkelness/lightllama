//go:build lightllama_cuda && !(linux && cgo)

package gpu

// cuda was requested at build time but this build cannot link the
// native binding (needs linux + CGO_ENABLED=1). Registering an
// explicitly unavailable backend keeps doctor/Select honest instead
// of silently dropping the request.

import (
	"fmt"
	"runtime"
)

func init() {
	reason := fmt.Sprintf("built for %s/%s without the native %s binding; rebuild on linux with CGO_ENABLED=1 -tags lightllama_cuda",
		runtime.GOOS, runtime.GOARCH, KindCUDA)
	registerCompiled(KindCUDA, nativeFactory{
		probe: func() (bool, string) { return false, reason },
		create: func() (runner, error) {
			return nil, fmt.Errorf("%w: %s", ErrNotAvailable, reason)
		},
	})
}
