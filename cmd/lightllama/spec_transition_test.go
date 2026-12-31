package main

import "testing"

func TestSpecTransitionLearnsCommittedContext(t *testing.T) {
	var l specTransitionLearner
	l.observe(1, 2, 3)
	if got := l.draft([]int{1}, 2, 4); len(got) != 0 {
		t.Fatal("one observation")
	}
	l.observe(1, 2, 3)
	l.observe(2, 3, 4)
	l.observe(2, 3, 4)
	got := l.draft([]int{1}, 2, 4)
	if len(got) != 3 || got[0] != 2 || got[1] != 3 || got[2] != 4 {
		t.Fatal(got)
	}
	l.observe(1, 2, 9)
	if got := l.draft([]int{1}, 2, 4); len(got) != 0 {
		t.Fatal("conflicting observation")
	}
	for i := 0; i < specTransitionCapacity+100; i++ {
		l.observe(i+100, 2, 3)
	}
	if len(l.entries) > specTransitionCapacity {
		t.Fatal("unbounded table")
	}
}
