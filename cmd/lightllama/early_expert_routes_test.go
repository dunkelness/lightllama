package main

import (
	"reflect"
	"testing"
)

func TestRecurringEarlyExperts(t *testing.T) {
	current := []int{4, 3, 2, 1}
	last := []int{2, 3, 5}
	previous := []int{2, 7}
	if got := recurringEarlyExperts(current, last, previous, false); !reflect.DeepEqual(got, []int{2, 3}) {
		t.Fatalf("recurrence ranking %v", got)
	}
	if got := recurringEarlyExperts(current, last, previous, true); !reflect.DeepEqual(got, []int{2, 3, 4, 1}) {
		t.Fatalf("warm ranking %v", got)
	}
}
