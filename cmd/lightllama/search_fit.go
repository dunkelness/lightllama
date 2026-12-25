package main

import (
	"fmt"
	"strings"
)

func (h hfSearchModel) fileSize(file string) int64 {
	var total int64
	expanded, _ := expandShardFiles(file)
	want := map[string]bool{}
	for _, f := range expanded {
		want[f] = true
	}
	if len(want) == 0 {
		want[file] = true
	}
	for _, s := range h.Siblings {
		if want[s.Filename] {
			n := s.Size
			if n == 0 {
				n = s.LFS.Size
			}
			total += n
		}
	}
	return total
}
func formatHFSearchFit(models []hfSearchModel, maxFiles int, all bool, hw hardwareProfile) string {
	var b strings.Builder
	shown := 0
	for _, h := range models {
		var usable []string
		for _, f := range h.ggufFiles() {
			lower := strings.ToLower(f)
			if !all && (strings.Contains(lower, "mmproj") || strings.Contains(lower, "imatrix")) {
				continue
			}
			usable = append(usable, f)
		}
		if len(usable) == 0 {
			continue
		}
		shown++
		gated := ""
		if h.Gated != nil && h.Gated != false {
			gated = " gated"
		}
		fmt.Fprintf(&b, "%s downloads=%d likes=%d arch=%s params=%d context=%d%s\n", h.ID, h.Downloads, h.Likes, h.GGUF.Architecture, h.GGUF.Total, h.GGUF.Context, gated)
		for i, f := range usable {
			if i >= maxFiles {
				fmt.Fprintf(&b, "  ... +%d more variants\n", len(usable)-maxFiles)
				break
			}
			size := h.fileSize(f)
			sizeGB := float64(size) / 1e9
			kind := "dense"
			if strings.Contains(strings.ToLower(h.ID+f), "a3b") || strings.Contains(strings.ToLower(h.ID), "moe") {
				kind = "moe"
			}
			verdict := "[? UNKNOWN] size not in HF listing; analyze maps headers only"
			if size > 0 {
				verdict = fitVerdict(Model{Name: h.ID + ":" + f, SizeGB: sizeGB, Kind: kind}, hw)
			}
			fmt.Fprintf(&b, "  %s quant=%s size≈%.3fGB %s\n", f, quantizationOf(f), sizeGB, verdict)
			fmt.Fprintf(&b, "    lightllama analyze %s:%s\n    lightllama pull %s:%s\n    lightllama run %s:%s\n", h.ID, f, h.ID, f, h.ID, f)
		}
	}
	if shown == 0 {
		b.WriteString("No usable GGUF chat models found. Try --all or another query.\n")
	}
	return b.String()
}
