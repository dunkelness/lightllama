package gpu

import (
	"fmt"
	"strings"
	"testing"

	"github.com/dunkelness/lightllama/internal/iqgrid"
)

func TestMetalIQCodebookWords(t *testing.T) {
	src, _ := Source(KindMetal)
	for name, values := range map[string][]uint32{
		"ll_iq1s_grid": func() []uint32 {
			out := make([]uint32, 0, 4096)
			for _, v := range iqgrid.IQ1S {
				out = append(out, uint32(v), uint32(v>>32))
			}
			return out
		}(),
		"ll_iq3s_grid": iqgrid.IQ3S[:],
	} {
		var expected strings.Builder
		fmt.Fprintf(&expected, "constant uint %s[%d] = {\n", name, len(values))
		for i, v := range values {
			if i%8 == 0 {
				expected.WriteString("    ")
			}
			fmt.Fprintf(&expected, "0x%08xu,", v)
			if i%8 == 7 {
				expected.WriteByte('\n')
			} else {
				expected.WriteByte(' ')
			}
		}
		expected.WriteString("};")
		if !strings.Contains(src, expected.String()) {
			t.Fatalf("%s: Metal grid differs from canonical Go grid", name)
		}
	}
}

func TestIQBackendCapabilities(t *testing.T) {
	for _, typ := range []uint32{TypeIQ1_S, TypeIQ3_S, TypeIQ2_XXS, TypeIQ2_XS, TypeIQ3_XXS, TypeIQ2_S, TypeIQ4_XS, TypeIQ1_M} {
		if !MatVecSupportedTypeFor(KindMetal, typ) || !MatVecSupportedTypeFor(KindCPU, typ) ||
			MatVecSupportedTypeFor(KindCUDA, typ) || MatVecSupportedTypeFor(KindVulkan, typ) {
			t.Fatalf("incorrect backend capability for type %d", typ)
		}
	}
}
