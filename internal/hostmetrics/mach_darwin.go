//go:build darwin && cgo

package hostmetrics

/*
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/task_info.h>
#include <stdint.h>
typedef struct {
	uint64_t total, idle, free_bytes, available_bytes, rss, footprint;
} ll_top_mach;

static ll_top_mach ll_read_top_mach(void) {
	ll_top_mach out = {0};
	mach_port_t host = mach_host_self();
	host_cpu_load_info_data_t cpu;
	mach_msg_type_number_t n = HOST_CPU_LOAD_INFO_COUNT;
	if (host_statistics(host, HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &n) == KERN_SUCCESS) {
		for (int i = 0; i < CPU_STATE_MAX; ++i) out.total += cpu.cpu_ticks[i];
		out.idle = cpu.cpu_ticks[CPU_STATE_IDLE];
	}
	vm_statistics64_data_t vm;
	n = HOST_VM_INFO64_COUNT;
	vm_size_t page = 0;
	if (host_page_size(host, &page) == KERN_SUCCESS &&
	    host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &n) == KERN_SUCCESS) {
		out.free_bytes = (uint64_t)vm.free_count * page;
		// Inactive pages are potentially reclaimable, not literally free.
		out.available_bytes = ((uint64_t)vm.free_count + vm.inactive_count) * page;
	}
	mach_port_deallocate(mach_task_self(), host);
	mach_task_basic_info_data_t basic;
	n = MACH_TASK_BASIC_INFO_COUNT;
	if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&basic, &n) == KERN_SUCCESS)
		out.rss = basic.resident_size;
	task_vm_info_data_t taskvm;
	n = TASK_VM_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&taskvm, &n) == KERN_SUCCESS)
		out.footprint = taskvm.phys_footprint;
	return out;
}
*/
import "C"

// Sample contains raw Mach counters. The cgo translation unit is kept
// outside the command package so its Go ARM64/AMD64 assembly stays enabled.
type Sample struct {
	Total, Idle uint64
	FreeBytes, AvailableBytes, RSS, Footprint int64
}

func Read() Sample {
	v := C.ll_read_top_mach()
	return Sample{
		Total:uint64(v.total), Idle:uint64(v.idle),
		FreeBytes:int64(v.free_bytes),AvailableBytes:int64(v.available_bytes),
		RSS:int64(v.rss),Footprint:int64(v.footprint),
	}
}
