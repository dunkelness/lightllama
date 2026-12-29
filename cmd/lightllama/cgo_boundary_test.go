package main

import (
 "go/parser"
 "go/token"
 "os"
 "strings"
 "testing"
)

// Go disallows Go assembly files in a cgo package. Linux CI cannot
// compile the Darwin-specific files, so enforce this package boundary
// there too instead of discovering it during an Apple Silicon update.
func TestGPUCommandPackageDoesNotUseCgo(t *testing.T) {
 entries,err:=os.ReadDir(".")
 if err!=nil {t.Fatal(err)}
 for _,entry:=range entries {
  if entry.IsDir() || !strings.HasSuffix(entry.Name(),".go") || strings.HasSuffix(entry.Name(),"_test.go") {continue}
  f,err:=parser.ParseFile(token.NewFileSet(),entry.Name(),nil,parser.ImportsOnly)
  if err!=nil {t.Fatal(err)}
  for _,imp:=range f.Imports {
   if imp.Path.Value=="\"C\"" {
    t.Errorf("%s imports C in the Go assembly package; move cgo into an internal package",entry.Name())
   }
  }
 }
}
