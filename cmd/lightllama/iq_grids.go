package main

import "github.com/dunkelness/lightllama/internal/iqgrid"

// IQ codebook tables, copied verbatim (values and order) from GGML's
// ggml-common.h: iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid,
// iq3s_grid, iq1s_grid, ksigns_iq2xs and kvalues_iq4nl. Each grid
// entry packs one signed/unsigned byte per output value, least
// significant byte first. SHA-256 of the little-endian table bytes is
// pinned in iq_test.go so a transcription slip cannot pass silently.
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files (the
// "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to
// the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
// BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
// ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
// CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

var ksignsIQ2XS = &iqgrid.SignsIQ2XS
var kvaluesIQ4NL = [16]int8{
	-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
}
var iq2xxsGrid = &iqgrid.IQ2XXS
var iq2xsGrid = &iqgrid.IQ2XS
var iq2sGrid = &iqgrid.IQ2S
var iq1sGrid = &iqgrid.IQ1S
var iq3xxsGrid = &iqgrid.IQ3XXS
var iq3sGrid = &iqgrid.IQ3S
