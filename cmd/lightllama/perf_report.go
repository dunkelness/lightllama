package main

import (
 "fmt"
 "strings"
 "sync/atomic"
 "time"
 "github.com/dunkelness/lightllama/internal/gpu"
)

// Process counters are sampled at the beginning/end of each native turn.
// Speculation may complete across turn boundaries; these are deltas, not
// percentages of a single batch.
var (
 decodeCheckpointHits,trunkPrefetchHotSkipped,trunkPrefetchBusySkipped atomic.Int64
 sampledSpecTrials,sampledSpecReplays atomic.Int64
 ssdReadJoined,ssdReadBytesAvoided atomic.Int64
 expertStageRequests atomic.Int64
 expertStageReady atomic.Int64
 expertStageUsed atomic.Int64
 expertStageDropped atomic.Int64
 expertStageMisses atomic.Int64
 expertPlanNS atomic.Int64
 expertPlanCalls atomic.Int64
 expertPlanFast,expertPlanRecordNS,expertPlanPredictNS,expertPlanScheduleNS atomic.Int64
 mergedHeadGroups,mergedHeadRows atomic.Int64
 expertPlannerHits,expertPlannerMisses,expertFarWarmSkipped atomic.Int64
 plePageLookups,plePageFallbacks atomic.Int64
 cdnRAMOnlyAdmittedBytes,cdnRAMOnlyUsedBytes,cdnRAMOnlyWastedBytes,cdnAsyncSmallStores atomic.Int64
 expertPrefetchReadyRAM,expertPrefetchReadySSD,expertPrefetchLateJoins,expertPrefetchLateNS,plePrefillJoinNS atomic.Int64
)
// Classify actual CDN misses, not predicted cache probes. Hashed
// embeddings can be only a few hundred bytes but pay full HTTP latency.
var cdnMissClassNames=[...]string{"ple","embedding","expert","head","header","other"}
var cdnMissClassCount,cdnMissClassBytes [6]atomic.Int64
func recordCDNMissClass(key string,size int64) {
 i:=5
 switch {
 case strings.Contains(key,"per_layer_token_embd"):i=0
 case strings.Contains(key,"token_embd"):i=1
 case strings.Contains(key,":expert"):i=2
 case strings.Contains(key,"output.weight"):i=3
 case strings.Contains(key,":header:"):i=4
 }
 cdnMissClassCount[i].Add(1);cdnMissClassBytes[i].Add(size)
}
type perfSnapshot struct {
 gpu telemetryGPU
 requested, ready, used, dropped, misses, planNS, plans int64
 quietPlans,partialSharedGroups,ssmCoreNS,vectorCacheHits int64
 fastPlans,planRecordNS,planPredictNS,planScheduleNS,headMergedGroups,headMergedRows int64
 trunkHits,trunkBytes,trunkFallbacks,trunkPrefetchSkipped int64
 commandWallNS, uploadWallNS, residentHeadHits,residentExpertHits,gpuSpecSkipped int64
 queueCommandNS,queueMaintenanceNS,commandHoldNS,maintenanceHoldNS uint64
 moeJoinTries,moeJoinGroups,moeJoinWaitNS int64
 atomicHotGroups,qsaWideGroups,plePairGroups int64
 projectionMultiGroups,projectionMultiPositions,projectionMultiWaits int64
 mixedMoEGroups,mixedMoEExperts,sharedMoEGroups,specMoEGroups,specMoEJobs,decodeCheckpointHits,trunkPrefetchHotSkipped,trunkPrefetchBusySkipped,sampledSpecTrials,sampledSpecReplays,hcMixGroups,hcMixMultiGroups,hcMixMultiPositions,cheapTrials,cheapAccepted,learnedTrials,learnedAccepted,contextTrials,contextAccepted,sharedJoinGroups,sharedJoinTries,sharedJoinWaitNS,specSharedGroups,specSharedPositions,warmScoreSkipped int64
 cpuSeconds float64
 unsupportedTypes [64]int64
 moeMismatch int64
 routeJoinNS int64
 stalePlans,ramOnlyAdmitted,ramOnlyUsed,ramOnlyWasted,asyncSmallStores int64
 expertPlannerHits,expertPlannerMisses,expertFarWarmSkipped,plePageLookups,plePageFallbacks int64
 localMissHits,localMissProbes int64
 ssdReadJoined,ssdReadBytesAvoided int64
 sharedUploads,sharedBytes,sharedFallbacks int64
 sharedHits,sharedHitBytes,sharedOverlap int64
 pleFetchNS,pleJoinNS,pleRows int64
 expertPrefetchReadyRAM,expertPrefetchReadySSD,expertPrefetchLateJoins,expertPrefetchLateNS,plePrefillJoinNS int64
 cdnClassCount,cdnClassBytes [6]int64
 multiGroups,multiPositions int64
 multiFFNGroups,multiFFNPositions,ssmPairGroups int64
 prefillPositions,prefillChunks,prefillReused,prefillNS,farPlanNS int64
 embeddingAvoided,pleAvoided,tuneUps,tuneDowns,leadChanges int64
 specTrialNS,specCooldownSkips,closerRetries,specCalibrationSkips int64
 specPrepNS,specForwardNS,specSampleNS,specRollbackNS,specPostNS,specTimedTrials,specCommitted,normalForwardNS,normalForwardCount int64
 residencyQueued,residencyUploaded,residencyBytes,residencyUsed,residencyWasted,residencyBusy,residencyExpired,residencyBudgetSkipped,residencyDraftHints,residencyThrottled,residencyAlreadyReady int64
 tokenRouteStoreLoaded,tokenRouteStoreSaved int64
 headMultiGroups,headMultiPositions,headMultiRejects,residentPrefillExperts,residentPrefillBytes,heatPromotions,stageDemandJoined,stageDemandJoinNS,stageDemandJoinTimeout int64
 intermediateProbes,intermediateHits,intermediateNS,earlyCandidates int64
 earlyTrials,earlyDrafted,earlyAccepted,earlyLayers,earlyLearned,earlyHead int64
 earlyObservations,earlyNoCandidate int64
 tokenRouteQueries,tokenRoutePredictions,tokenRouteHits,tokenRouteStaged int64
 tokenRouteLearned,tokenRouteBatchSamples,tokenRouteCDNBytes,tokenRouteCDNSkipped int64
 modelEmbeddingHits,modelPLEHits int64
 gpuShadowHints,gpuShadowEvicted,deadlineClamps,stageSkipped int64
 farPredicted,farHits,farScheduled [maxExpertLookahead+1]int64
}
func capturePerfSnapshot() perfSnapshot {
 p:=perfSnapshot{gpu:snapshotGPUDispatch(),requested:expertStageRequests.Load(),ready:expertStageReady.Load(),used:expertStageUsed.Load(),dropped:expertStageDropped.Load(),misses:expertStageMisses.Load(),planNS:expertPlanNS.Load(),plans:expertPlanCalls.Load()}
 p.quietPlans,p.partialSharedGroups,p.ssmCoreNS,p.vectorCacheHits=expertQuietWarmPlans.Load(),gpuPartialSharedMoEGroups.Load(),ssmCoreNS.Load(),qwen4VectorCacheHits.Load()
 p.fastPlans,p.planRecordNS,p.planPredictNS,p.planScheduleNS=expertPlanFast.Load(),expertPlanRecordNS.Load(),expertPlanPredictNS.Load(),expertPlanScheduleNS.Load()
 p.headMergedGroups,p.headMergedRows=mergedHeadGroups.Load(),mergedHeadRows.Load()
 p.trunkHits,p.trunkBytes,p.trunkFallbacks,p.trunkPrefetchSkipped=gpuTrunkHits.Load(),gpuTrunkBytes.Load(),gpuTrunkFallbacks.Load(),gpuTrunkPrefetchSkipped.Load()
 p.ssmPairGroups=gpuSSMPairGroups.Load()
 p.atomicHotGroups,p.qsaWideGroups,p.plePairGroups=gpuAtomicHotGroups.Load(),gpuQSAWideGroups.Load(),gpuPLEPairGroups.Load()
 p.projectionMultiGroups,p.projectionMultiPositions,p.projectionMultiWaits=gpuProjectionMultiGroups.Load(),gpuProjectionMultiPositions.Load(),gpuProjectionMultiWaitsSaved.Load()
 p.mixedMoEGroups,p.mixedMoEExperts,p.sharedMoEGroups=gpuMixedMoEGroups.Load(),gpuMixedMoEExperts.Load(),gpuSharedMoEGroups.Load()
 p.specMoEGroups,p.specMoEJobs=gpuSpecMoEGroups.Load(),gpuSpecMoEJobs.Load()
 p.decodeCheckpointHits=decodeCheckpointHits.Load()
 p.trunkPrefetchHotSkipped,p.trunkPrefetchBusySkipped=trunkPrefetchHotSkipped.Load(),trunkPrefetchBusySkipped.Load()
 p.sampledSpecTrials,p.sampledSpecReplays=sampledSpecTrials.Load(),sampledSpecReplays.Load()
 p.cheapTrials,p.cheapAccepted,p.learnedTrials,p.learnedAccepted=cheapSpecTrials.Load(),cheapSpecAccepted.Load(),learnedSpecTrials.Load(),learnedSpecAccepted.Load()
 p.contextTrials,p.contextAccepted=contextSpecTrials.Load(),contextSpecAccepted.Load()
 p.sharedJoinGroups,p.sharedJoinTries,p.sharedJoinWaitNS,p.specSharedGroups,p.specSharedPositions,p.warmScoreSkipped=gpuSharedJoinGroups.Load(),gpuSharedJoinTries.Load(),gpuSharedJoinWaitNS.Load(),gpuSpecSharedGroups.Load(),gpuSpecSharedPositions.Load(),lookaheadWarmScoreSkipped.Load()
 p.hcMixGroups=gpuHCMixGroups.Load();p.hcMixMultiGroups=gpuHCMixMultiGroups.Load();p.hcMixMultiPositions=gpuHCMixMultiPositions.Load()
 p.cpuSeconds,_=processCPUSeconds()
 p.routeJoinNS=routePlanJoinNS.Load()
 p.stalePlans=routePlanStaleSkipped.Load()
 p.ramOnlyAdmitted,p.ramOnlyUsed,p.ramOnlyWasted,p.asyncSmallStores=cdnRAMOnlyAdmittedBytes.Load(),cdnRAMOnlyUsedBytes.Load(),cdnRAMOnlyWastedBytes.Load(),cdnAsyncSmallStores.Load()
 p.expertPlannerHits,p.expertPlannerMisses,p.expertFarWarmSkipped=expertPlannerHits.Load(),expertPlannerMisses.Load(),expertFarWarmSkipped.Load()
 p.plePageLookups,p.plePageFallbacks=plePageLookups.Load(),plePageFallbacks.Load()
 p.sharedUploads,p.sharedBytes,p.sharedFallbacks=gpu.SharedWeightUploadStats()
 p.sharedHits,p.sharedHitBytes,p.sharedOverlap=sharedExpertHits.Load(),sharedExpertHitBytes.Load(),sharedExpertPages.overlapBytes()
 p.ssdReadJoined,p.ssdReadBytesAvoided=ssdReadJoined.Load(),ssdReadBytesAvoided.Load()
 p.localMissHits,p.localMissProbes=localGGUFMissHits.Load(),localGGUFMissProbes.Load()
 p.pleFetchNS,p.pleJoinNS,p.pleRows=pleFetchNS.Load(),pleJoinNS.Load(),pleRowsFetched.Load()
 p.expertPrefetchReadyRAM,p.expertPrefetchReadySSD=expertPrefetchReadyRAM.Load(),expertPrefetchReadySSD.Load()
 p.expertPrefetchLateJoins,p.expertPrefetchLateNS, p.plePrefillJoinNS=expertPrefetchLateJoins.Load(),expertPrefetchLateNS.Load(),plePrefillJoinNS.Load()
 for i:=range p.cdnClassCount {p.cdnClassCount[i]=cdnMissClassCount[i].Load();p.cdnClassBytes[i]=cdnMissClassBytes[i].Load()}
 p.gpuSpecSkipped=gpuSpeculationSkipped.Load()
 p.gpuShadowHints,p.gpuShadowEvicted,p.deadlineClamps,p.stageSkipped=gpuShadowHints.Load(),gpuShadowEvictedBytes.Load(),prefetchDeadlineClamps.Load(),stageProbeSkipped.Load()
 p.earlyCandidates=earlyRouteStageCandidates.Load()
 p.tokenRouteQueries,p.tokenRoutePredictions,p.tokenRouteHits,p.tokenRouteStaged=tokenRouteQueries.Load(),tokenRoutePredictions.Load(),tokenRouteHits.Load(),tokenRouteStaged.Load()
 p.tokenRouteLearned,p.tokenRouteBatchSamples,p.tokenRouteCDNBytes,p.tokenRouteCDNSkipped=tokenRouteLearned.Load(),tokenRouteBatchSamplesSeen.Load(),tokenRouteCDNBytes.Load(),tokenRouteCDNSkipped.Load()
 p.earlyTrials,p.earlyDrafted,p.earlyAccepted,p.earlyLayers,p.earlyLearned,p.earlyHead=earlySpecTrials.Load(),earlySpecDrafted.Load(),earlySpecAccepted.Load(),earlySpecReusedLayers.Load(),earlySpecLearned.Load(),earlySpecHead.Load()
 p.earlyObservations,p.earlyNoCandidate=earlyDraftObservations.Load(),earlyDraftNoCandidate.Load()
 p.modelEmbeddingHits,p.modelPLEHits=modelEmbeddingHits.Load(),modelPLEHits.Load()
 p.intermediateProbes,p.intermediateHits,p.intermediateNS=intermediateProbeCount.Load(),intermediateProbeHits.Load(),intermediateProbeNS.Load()
 p.headMultiGroups,p.headMultiPositions,p.headMultiRejects=gpuHeadMultiGroups.Load(),gpuHeadMultiPositions.Load(),gpuHeadMultiRejects.Load()
 p.residentPrefillExperts,p.residentPrefillBytes,p.heatPromotions=gpuResidentPrefillExperts.Load(),gpuResidentPrefillBytes.Load(),gpuHeatPromotions.Load()
 p.stageDemandJoined,p.stageDemandJoinNS,p.stageDemandJoinTimeout=stageDemandJoined.Load(),stageDemandJoinNS.Load(),stageDemandJoinTimeout.Load()
 p.specTrialNS,p.specCooldownSkips,p.closerRetries=specTrialNS.Load(),specCooldownSkips.Load(),lookaheadCloserRetries.Load()
 p.specCalibrationSkips=specCalibrationSkips.Load()
 p.specPrepNS,p.specForwardNS,p.specSampleNS,p.specRollbackNS,p.specPostNS,p.specTimedTrials,p.specCommitted,p.normalForwardNS,p.normalForwardCount=qwenSpecPrepNS.Load(),qwenSpecForwardNS.Load(),qwenSpecSampleNS.Load(),qwenSpecRollbackNS.Load(),qwenSpecPostNS.Load(),qwenSpecTimedTrials.Load(),qwenSpecCommitted.Load(),qwenNormalNS.Load(),qwenNormalCount.Load()
 p.residencyThrottled,p.residencyAlreadyReady=gpuResidencyThrottled.Load(),gpuResidencyAlreadyReady.Load()
 p.residencyQueued,p.residencyUploaded,p.residencyBytes,p.residencyUsed,p.residencyWasted,p.residencyBusy,p.residencyExpired,p.residencyBudgetSkipped,p.residencyDraftHints=gpuResidencyQueued.Load(),gpuResidencyUploaded.Load(),gpuResidencyBytes.Load(),gpuResidencyUsed.Load(),gpuResidencyWasted.Load(),gpuResidencyBusy.Load(),gpuResidencyExpired.Load(),gpuResidencyBudgetSkipped.Load(),gpuResidencyDraftHints.Load()
 p.tokenRouteStoreLoaded,p.tokenRouteStoreSaved=tokenRouteStoreLoaded.Load(),tokenRouteStoreSaved.Load()
 p.embeddingAvoided,p.pleAvoided,p.tuneUps,p.tuneDowns,p.leadChanges=prefillEmbeddingRowsAvoided.Load(),prefillPLERowsAvoided.Load(),prefillTuneUps.Load(),prefillTuneDowns.Load(),lookaheadLeadChanges.Load()
 p.prefillPositions,p.prefillChunks,p.prefillReused,p.prefillNS,p.farPlanNS=prefillPositionCount.Load(),prefillChunkCount.Load(),prefillReusedCount.Load(),prefillTotalNS.Load(),lookaheadPlanNS.Load()
 for d:=2;d<=maxExpertLookahead;d++ {p.farPredicted[d]=lookaheadPredicted[d].Load();p.farHits[d]=lookaheadHits[d].Load();p.farScheduled[d]=lookaheadScheduled[d].Load()}
 if d:=activeGPUDispatcher.Load();d!=nil {
  p.commandWallNS=d.commandWallNS.Load()
  if b,ok:=d.backend.(interface{GPUQueueWaitNanoseconds()(uint64,uint64)});ok{p.queueCommandNS,p.queueMaintenanceNS=b.GPUQueueWaitNanoseconds()}
  if b,ok:=d.backend.(interface{GPUQueueHoldNanoseconds()(uint64,uint64)});ok{p.commandHoldNS,p.maintenanceHoldNS=b.GPUQueueHoldNanoseconds()}
  p.moeJoinTries,p.moeJoinGroups,p.moeJoinWaitNS=moeJoinTries.Load(),moeJoinGroups.Load(),moeJoinWaitNS.Load()
  p.multiGroups,p.multiPositions=d.multiGroups.Load(),d.multiPositions.Load()
  p.multiFFNGroups,p.multiFFNPositions=d.multiFFNGroups.Load(),d.multiFFNPositions.Load()
  for i:=range p.unsupportedTypes {p.unsupportedTypes[i]=d.unsupportedTypes[i].Load()}
  p.moeMismatch=d.moeMismatch.Load()
  p.uploadWallNS=d.uploadWallNS.Load()
  p.residentHeadHits=d.residentHeadHits.Load()
  p.residentExpertHits=d.residentExpertHits.Load()
  p.gpu.Fallbacks=d.fallbackUnsupported.Load()+d.fallbackSmall.Load()+d.fallbackBudget.Load()+d.fallbackAdmission.Load()+d.fallbackError.Load()
 }
 return p
}
func formatPerfReport(t *turnStats, a,b perfSnapshot) string {
 var s strings.Builder
 decode, ttft := "n/d", "n/d"
 if t.DecodeKnown { decode=fmt.Sprintf("%.2f",t.DecodeTokPerS) }
 if t.TTFTKnown { ttft=fmt.Sprintf("%.3f",t.TTFT.Seconds()) }
 fmt.Fprintf(&s,"[perf] tokens=%d decode_tok_s=%s ttft_s=%s total_s=%.3f backend=%s\n",t.GeneratedTokens,decode,ttft,t.Total.Seconds(),b.gpu.Backend)
 gpuTime := "n/d"
 if b.gpu.CommandNS>a.gpu.CommandNS { gpuTime=fmt.Sprintf("%.3f",float64(b.gpu.CommandNS-a.gpu.CommandNS)/1e9) }
 fmt.Fprintf(&s,"[perf] gpu_device_s=%s commands=%d projections=%d moe_groups=%d moe_experts=%d uploads=%d gpu_hits=%d gpu_evictions=%d gpu_call_sum_s=%.3f gpu_upload_sum_s=%.3f fallback_attempts=%d head_resident_hits=%d expert_resident_hits=%d gpu_prefetch_skips=%d\n",gpuTime,b.gpu.Commands-a.gpu.Commands,b.gpu.Projections-a.gpu.Projections,b.gpu.MoEGroups-a.gpu.MoEGroups,b.gpu.MoEExperts-a.gpu.MoEExperts,b.gpu.Uploads-a.gpu.Uploads,b.gpu.CacheHits-a.gpu.CacheHits,b.gpu.Evictions-a.gpu.Evictions,time.Duration(b.commandWallNS-a.commandWallNS).Seconds(),time.Duration(b.uploadWallNS-a.uploadWallNS).Seconds(),b.gpu.Fallbacks-a.gpu.Fallbacks,b.residentHeadHits-a.residentHeadHits,b.residentExpertHits-a.residentExpertHits,b.gpuSpecSkipped-a.gpuSpecSkipped)
 if b.commandHoldNS>a.commandHoldNS{fmt.Fprintf(&s,"[perf] gpu_command_exclusive_s=%.3f gpu_maintenance_exclusive_s=%.3f\n",float64(b.commandHoldNS-a.commandHoldNS)/1e9,float64(b.maintenanceHoldNS-a.maintenanceHoldNS)/1e9)}
 fmt.Fprintf(&s,"[perf] gpu_queue_command_sum_s=%.3f gpu_queue_maintenance_sum_s=%.3f moe_join_tries=%d moe_join_groups=%d moe_join_wait_sum_s=%.3f\n",float64(b.queueCommandNS-a.queueCommandNS)/1e9,float64(b.queueMaintenanceNS-a.queueMaintenanceNS)/1e9,b.moeJoinTries-a.moeJoinTries,b.moeJoinGroups-a.moeJoinGroups,float64(b.moeJoinWaitNS-a.moeJoinWaitNS)/1e9)
 fmt.Fprintf(&s,"[perf] decode_checkpoint_hits=%d trunk_prefetch_hot_skipped=%d trunk_prefetch_busy_skipped=%d\n",b.decodeCheckpointHits-a.decodeCheckpointHits,b.trunkPrefetchHotSkipped-a.trunkPrefetchHotSkipped,b.trunkPrefetchBusySkipped-a.trunkPrefetchBusySkipped)
 fmt.Fprintf(&s,"[perf] cheap_spec_trials=%d cheap_spec_extra_accepted=%d learned_spec_trials=%d learned_spec_extra_accepted=%d\n",b.cheapTrials-a.cheapTrials,b.cheapAccepted-a.cheapAccepted,b.learnedTrials-a.learnedTrials,b.learnedAccepted-a.learnedAccepted)
 fmt.Fprintf(&s,"[perf] context_spec_trials=%d context_spec_extra_accepted=%d shared_join_groups=%d shared_join_tries=%d shared_join_wait_s=%.3f spec_shared_groups=%d spec_shared_positions=%d warm_far_scores_skipped=%d\n",b.contextTrials-a.contextTrials,b.contextAccepted-a.contextAccepted,b.sharedJoinGroups-a.sharedJoinGroups,b.sharedJoinTries-a.sharedJoinTries,float64(b.sharedJoinWaitNS-a.sharedJoinWaitNS)/1e9,b.specSharedGroups-a.specSharedGroups,b.specSharedPositions-a.specSharedPositions,b.warmScoreSkipped-a.warmScoreSkipped)
 fmt.Fprintf(&s,"[perf] hc_mix_groups=%d hc_mix_multi_groups=%d hc_mix_multi_positions=%d\n",b.hcMixGroups-a.hcMixGroups,b.hcMixMultiGroups-a.hcMixMultiGroups,b.hcMixMultiPositions-a.hcMixMultiPositions)
 fmt.Fprintf(&s,"[perf] sampled_spec_trials=%d sampled_spec_replays=%d\n",b.sampledSpecTrials-a.sampledSpecTrials,b.sampledSpecReplays-a.sampledSpecReplays)
 fmt.Fprintf(&s,"[perf] spec_moe_groups=%d spec_moe_jobs=%d\n",b.specMoEGroups-a.specMoEGroups,b.specMoEJobs-a.specMoEJobs)
 fmt.Fprintf(&s,"[perf] mixed_moe_groups=%d mixed_moe_experts=%d shared_moe_groups=%d\n",b.mixedMoEGroups-a.mixedMoEGroups,b.mixedMoEExperts-a.mixedMoEExperts,b.sharedMoEGroups-a.sharedMoEGroups)
 fmt.Fprintf(&s,"[perf] projection_multi_groups=%d projection_multi_positions=%d projection_multi_waits_avoided=%d\n",b.projectionMultiGroups-a.projectionMultiGroups,b.projectionMultiPositions-a.projectionMultiPositions,b.projectionMultiWaits-a.projectionMultiWaits)
 fmt.Fprintf(&s,"[perf] atomic_hot_groups=%d qsa_wide_groups=%d ple_pair_groups=%d\n",b.atomicHotGroups-a.atomicHotGroups,b.qsaWideGroups-a.qsaWideGroups,b.plePairGroups-a.plePairGroups)
 fmt.Fprintf(&s,"[perf] moe_attempts=%d moe_singletons=%d moe_reject_shape=%d type=%d small=%d cache=%d launch=%d cpu_small=%d cpu_unsupported=%d cpu_budget=%d cpu_admission=%d cpu_errors=%d\n",b.gpu.MoEAttempts-a.gpu.MoEAttempts,b.gpu.MoESingletons-a.gpu.MoESingletons,b.gpu.MoERejectShape-a.gpu.MoERejectShape,b.gpu.MoERejectType-a.gpu.MoERejectType,b.gpu.MoERejectSize-a.gpu.MoERejectSize,b.gpu.MoERejectCache-a.gpu.MoERejectCache,b.gpu.MoERejectLaunch-a.gpu.MoERejectLaunch,b.gpu.FallbackSmall-a.gpu.FallbackSmall,b.gpu.FallbackUnsupported-a.gpu.FallbackUnsupported,b.gpu.FallbackBudget-a.gpu.FallbackBudget,b.gpu.FallbackAdmission-a.gpu.FallbackAdmission,b.gpu.FallbackError-a.gpu.FallbackError)
 fmt.Fprintf(&s,"[perf] moe_mixed_type=%d unsupported_types=",b.moeMismatch-a.moeMismatch)
 for i,n:=range b.unsupportedTypes {if delta:=n-a.unsupportedTypes[i];delta>0 {fmt.Fprintf(&s,"%s:%d,",ggmlTypeName(uint32(i)),delta)}}
 s.WriteByte('\n')
 fmt.Fprintf(&s,"[perf] io_wall_s=%.3f network_sum_s=%.3f ssd_sum_s=%.3f local_sum_s=%.3f gate_sum_s=%.3f cdn_mb=%.2f cache_ram_hits=%d ssd_hits=%d misses=%d\n",t.IOWall.Seconds(),t.NetworkWait.Seconds(),t.SSDWait.Seconds(),t.LocalWait.Seconds(),t.GateWait.Seconds(),float64(t.Cache.CDNBytes)/(1<<20),t.Cache.MemHits,t.Cache.SSDHits,t.Cache.Misses)
 fmt.Fprint(&s,"[perf] cdn_demand_by_type=")
 for i,name:=range cdnMissClassNames {fmt.Fprintf(&s,"%s:%d/%.2fMiB ",name,b.cdnClassCount[i]-a.cdnClassCount[i],float64(b.cdnClassBytes[i]-a.cdnClassBytes[i])/(1<<20))}
 fmt.Fprintln(&s)
 fmt.Fprintf(&s,"[perf] metal_shared_uploads=%d metal_copy_avoided_mib=%.2f metal_shared_fallbacks=%d\n",b.sharedUploads-a.sharedUploads,float64(b.sharedBytes-a.sharedBytes)/(1<<20),b.sharedFallbacks-a.sharedFallbacks)
 fmt.Fprintf(&s,"[perf] shared_cache_hits=%d shared_cache_mib=%.2f shared_overlap_mib=%.2f\n",b.sharedHits-a.sharedHits,float64(b.sharedHitBytes-a.sharedHitBytes)/(1<<20),float64(b.sharedOverlap)/(1<<20))
 fmt.Fprintf(&s,"[perf] ssd_shared_reads=%d ssd_duplicate_mib_avoided=%.2f\n",b.ssdReadJoined-a.ssdReadJoined,float64(b.ssdReadBytesAvoided-a.ssdReadBytesAvoided)/(1<<20))
 fmt.Fprintf(&s,"[perf] local_negative_hits=%d local_path_probes=%d ple_rows=%d ple_fetch_sum_s=%.3f ple_join_s=%.3f\n",b.localMissHits-a.localMissHits,b.localMissProbes-a.localMissProbes,b.pleRows-a.pleRows,time.Duration(b.pleFetchNS-a.pleFetchNS).Seconds(),time.Duration(b.pleJoinNS-a.pleJoinNS).Seconds())
 fmt.Fprintf(&s,"[perf] predict_hits=%d predicted=%d routed=%d prefetch_used_mb=%.2f prefetch_wasted_mb=%.2f plan_calls=%d plan_s=%.3f staged=%d ready=%d used=%d dropped=%d not_local=%d\n",t.Cache.PredictHits,t.Cache.PredictTotal,t.Cache.PredictActual,float64(t.Cache.PrefetchUsedBytes)/(1<<20),float64(t.Cache.PrefetchWastedBytes)/(1<<20),b.plans-a.plans,time.Duration(b.planNS-a.planNS).Seconds(),b.requested-a.requested,b.ready-a.ready,b.used-a.used,b.dropped-a.dropped,b.misses-a.misses)
 fmt.Fprintf(&s,"[perf] expert_prefetch_ready_ram=%d ready_ssd=%d late_joins=%d late_wait_sum_s=%.3f ple_prefill_join_s=%.3f\n",b.expertPrefetchReadyRAM-a.expertPrefetchReadyRAM,b.expertPrefetchReadySSD-a.expertPrefetchReadySSD,b.expertPrefetchLateJoins-a.expertPrefetchLateJoins,time.Duration(b.expertPrefetchLateNS-a.expertPrefetchLateNS).Seconds(),time.Duration(b.plePrefillJoinNS-a.plePrefillJoinNS).Seconds())
 fmt.Fprintf(&s,"[perf] stale_route_plans=%d cdn_ram_only_admitted_mib=%.3f ram_only_used_mib=%.3f ram_only_wasted_mib=%.3f async_small_stores=%d\n",b.stalePlans-a.stalePlans,float64(b.ramOnlyAdmitted-a.ramOnlyAdmitted)/(1<<20),float64(b.ramOnlyUsed-a.ramOnlyUsed)/(1<<20),float64(b.ramOnlyWasted-a.ramOnlyWasted)/(1<<20),b.asyncSmallStores-a.asyncSmallStores)
 fmt.Fprintf(&s,"[perf] gpu_shadow_hints=%d gpu_shadow_evicted_mib=%.2f prefetch_deadline_clamps=%d stage_probe_skipped=%d\n",b.gpuShadowHints-a.gpuShadowHints,float64(b.gpuShadowEvicted-a.gpuShadowEvicted)/(1<<20),b.deadlineClamps-a.deadlineClamps,b.stageSkipped-a.stageSkipped)
 fmt.Fprintf(&s,"[perf] gpu_prefill_ffn_groups=%d gpu_prefill_ffn_positions=%d gpu_ssm_pair_groups=%d\n",b.multiFFNGroups-a.multiFFNGroups,b.multiFFNPositions-a.multiFFNPositions,b.ssmPairGroups-a.ssmPairGroups)
 fmt.Fprintf(&s,"[perf] trunk_gpu_hits=%d trunk_host_weight_mib_avoided=%.2f trunk_host_fallbacks=%d trunk_prefetch_skips=%d\n",b.trunkHits-a.trunkHits,float64(b.trunkBytes-a.trunkBytes)/(1<<20),b.trunkFallbacks-a.trunkFallbacks,b.trunkPrefetchSkipped-a.trunkPrefetchSkipped)
 fmt.Fprintf(&s,"[perf] plan_fast=%d plan_record_s=%.3f plan_predict_s=%.3f plan_schedule_s=%.3f head_merged_groups=%d head_merged_rows=%d\n",b.fastPlans-a.fastPlans,time.Duration(b.planRecordNS-a.planRecordNS).Seconds(),time.Duration(b.planPredictNS-a.planPredictNS).Seconds(),time.Duration(b.planScheduleNS-a.planScheduleNS).Seconds(),b.headMergedGroups-a.headMergedGroups,b.headMergedRows-a.headMergedRows)
 fmt.Fprintf(&s,"[perf] quiet_warm_plans=%d partial_shared_moe_groups=%d ssm_core_sum_s=%.3f vector_cache_hits=%d\n",b.quietPlans-a.quietPlans,b.partialSharedGroups-a.partialSharedGroups,time.Duration(b.ssmCoreNS-a.ssmCoreNS).Seconds(),b.vectorCacheHits-a.vectorCacheHits)
 fmt.Fprintf(&s,"[perf] expert_plan_hits=%d expert_plan_misses=%d far_warm_skips=%d ple_page_lookups=%d ple_page_fallbacks=%d\n",b.expertPlannerHits-a.expertPlannerHits,b.expertPlannerMisses-a.expertPlannerMisses,b.expertFarWarmSkipped-a.expertFarWarmSkipped,b.plePageLookups-a.plePageLookups,b.plePageFallbacks-a.plePageFallbacks)
 fmt.Fprintf(&s,"[perf] model_embedding_row_hits=%d model_ple_row_hits=%d\n",b.modelEmbeddingHits-a.modelEmbeddingHits,b.modelPLEHits-a.modelPLEHits)
 fmt.Fprintf(&s,"[perf] early_route_stage_candidates=%d\n",b.earlyCandidates-a.earlyCandidates)
 fmt.Fprintf(&s,"[perf] early_learning_observations=%d early_no_candidate=%d\n",b.earlyObservations-a.earlyObservations,b.earlyNoCandidate-a.earlyNoCandidate)
 fmt.Fprintf(&s,"[perf] early_spec_trials=%d drafted=%d accepted=%d reused_layer_positions=%d learned=%d head=%d\n",b.earlyTrials-a.earlyTrials,b.earlyDrafted-a.earlyDrafted,b.earlyAccepted-a.earlyAccepted,b.earlyLayers-a.earlyLayers,b.earlyLearned-a.earlyLearned,b.earlyHead-a.earlyHead)
 fmt.Fprintf(&s,"[perf] intermediate_probe_hits=%d/%d intermediate_probe_s=%.3f\n",b.intermediateHits-a.intermediateHits,b.intermediateProbes-a.intermediateProbes,time.Duration(b.intermediateNS-a.intermediateNS).Seconds())
 if gpuResidencyEnabled() {fmt.Fprintf(&s,"[perf] residency_queued=%d uploaded_matrices=%d used_matrices=%d unused_evicted=%d upload_mib=%.2f busy=%d expired=%d budget_skips=%d draft_hints=%d throttled=%d already_ready=%d\n",b.residencyQueued-a.residencyQueued,b.residencyUploaded-a.residencyUploaded,b.residencyUsed-a.residencyUsed,b.residencyWasted-a.residencyWasted,float64(b.residencyBytes-a.residencyBytes)/(1<<20),b.residencyBusy-a.residencyBusy,b.residencyExpired-a.residencyExpired,b.residencyBudgetSkipped-a.residencyBudgetSkipped,b.residencyDraftHints-a.residencyDraftHints,b.residencyThrottled-a.residencyThrottled,b.residencyAlreadyReady-a.residencyAlreadyReady)}
 if b.tokenRouteQueries>a.tokenRouteQueries {fmt.Fprintf(&s,"[perf] token_route_queries=%d predicted=%d hits=%d stage_candidates=%d learned=%d prefill_samples=%d cdn_planned_mib=%.2f worker_busy_skips=%d store_loaded_process=%d store_saved=%d\n",b.tokenRouteQueries-a.tokenRouteQueries,b.tokenRoutePredictions-a.tokenRoutePredictions,b.tokenRouteHits-a.tokenRouteHits,b.tokenRouteStaged-a.tokenRouteStaged,b.tokenRouteLearned-a.tokenRouteLearned,b.tokenRouteBatchSamples-a.tokenRouteBatchSamples,float64(b.tokenRouteCDNBytes-a.tokenRouteCDNBytes)/(1<<20),b.tokenRouteCDNSkipped-a.tokenRouteCDNSkipped,b.tokenRouteStoreLoaded,b.tokenRouteStoreSaved-a.tokenRouteStoreSaved)}
 fmt.Fprintf(&s,"[perf] spec_head_multi_groups=%d positions=%d rejected=%d resident_prefill_experts=%d host_weight_mib_avoided=%.2f heat_promotions=%d stage_demand_joined=%d stage_join_s=%.3f stage_join_timeout=%d\n",b.headMultiGroups-a.headMultiGroups,b.headMultiPositions-a.headMultiPositions,b.headMultiRejects-a.headMultiRejects,b.residentPrefillExperts-a.residentPrefillExperts,float64(b.residentPrefillBytes-a.residentPrefillBytes)/(1<<20),b.heatPromotions-a.heatPromotions,b.stageDemandJoined-a.stageDemandJoined,time.Duration(b.stageDemandJoinNS-a.stageDemandJoinNS).Seconds(),b.stageDemandJoinTimeout-a.stageDemandJoinTimeout)
 if b.specTimedTrials>a.specTimedTrials || b.normalForwardCount>a.normalForwardCount {fmt.Fprintf(&s,"[perf] spec_timed_trials=%d spec_committed=%d spec_prepare_s=%.3f spec_forward_s=%.3f spec_sample_s=%.3f spec_rollback_s=%.3f spec_post_s=%.3f normal_forwards=%d normal_forward_s=%.3f\n",b.specTimedTrials-a.specTimedTrials,b.specCommitted-a.specCommitted,time.Duration(b.specPrepNS-a.specPrepNS).Seconds(),time.Duration(b.specForwardNS-a.specForwardNS).Seconds(),time.Duration(b.specSampleNS-a.specSampleNS).Seconds(),time.Duration(b.specRollbackNS-a.specRollbackNS).Seconds(),time.Duration(b.specPostNS-a.specPostNS).Seconds(),b.normalForwardCount-a.normalForwardCount,time.Duration(b.normalForwardNS-a.normalForwardNS).Seconds())}
 fmt.Fprintf(&s,"[perf] spec_auto_trial_s=%.3f spec_cooldown_skips=%d lookahead_closer_retries=%d calibration_skips=%d\n",time.Duration(b.specTrialNS-a.specTrialNS).Seconds(),b.specCooldownSkips-a.specCooldownSkips,b.closerRetries-a.closerRetries,b.specCalibrationSkips-a.specCalibrationSkips)
 fmt.Fprintf(&s,"[perf] prefill_embedding_rows_avoided=%d ple_rows_avoided=%d prefill_tune_up=%d prefill_tune_down=%d lookahead_lead_changes=%d\n",b.embeddingAvoided-a.embeddingAvoided,b.pleAvoided-a.pleAvoided,b.tuneUps-a.tuneUps,b.tuneDowns-a.tuneDowns,b.leadChanges-a.leadChanges)
 fmt.Fprintf(&s,"[perf] prefill_tokens=%d prefill_chunks=%d reused_prompt_tokens=%d prefill_s=%.3f lookahead_plan_s=%.3f route_plan_join_s=%.3f gpu_prefill_groups=%d gpu_prefill_positions=%d",b.prefillPositions-a.prefillPositions,b.prefillChunks-a.prefillChunks,b.prefillReused-a.prefillReused,time.Duration(b.prefillNS-a.prefillNS).Seconds(),time.Duration(b.farPlanNS-a.farPlanNS).Seconds(),time.Duration(b.routeJoinNS-a.routeJoinNS).Seconds(),b.multiGroups-a.multiGroups,b.multiPositions-a.multiPositions)
 for d:=2;d<=maxExpertLookahead;d++ {fmt.Fprintf(&s," h%d_hits=%d/%d h%d_plan_chunks=%d",d,b.farHits[d]-a.farHits[d],b.farPredicted[d]-a.farPredicted[d],d,b.farScheduled[d]-a.farScheduled[d])}
 s.WriteByte('\n')
 fmt.Fprintf(&s,"[perf] ram_rss_mib=%.1f peak_rss_mib=%.1f pressure=%d cpu_core_s=%.3f",float64(t.RSSBytes)/(1<<20),float64(t.PeakRSSBytes)/(1<<20),nativeResources.level.Load(),b.cpuSeconds-a.cpuSeconds)
 if b.gpu.ResidentKnown { fmt.Fprintf(&s," gpu_resident_charge_mib=%.1f gpu_budget_mib=%.1f",float64(b.gpu.ResidentBytes)/(1<<20),float64(b.gpu.BudgetBytes)/(1<<20)) }
 s.WriteByte('\n')
 return s.String()
}
