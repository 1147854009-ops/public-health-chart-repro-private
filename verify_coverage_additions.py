"""Coverage extensions: aggregate-only, not the chart reader."""
from pathlib import Path
from collections import defaultdict
import csv,re,numpy as np
R=Path(__file__).resolve().parent
def read(p):
 with (R/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
checks=0
def check(b,m):
 global checks
 checks+=1
 if not b:raise ValueError(m)
def eq(a,b,m):check(np.allclose(a,b,rtol=1e-10,atol=1e-9),f'{m}: {a} != {b}')
a=read('aggregates/coverage/anonymous_cluster_sufficient_statistics.csv');t=read('aggregates/coverage/paired_ci_checks.csv')
k=lambda q:tuple(q[x] for x in ('family','analysis','comparison','metric'))
G=defaultdict(list)
for x in a:G[k(x)].append(x)
check(len(a)==534 and len(t)==35 and len(G)==31,'anonymous cluster dimensions')
private=0
for x in t:
 g=sorted(G.get(k(x),[]),key=lambda q:int(q['anonymous_cluster_ordinal']))
 if x['cluster_stats_released']=='0':
  check(not g,'sparse cluster cells disclosed');private+=1;continue
 check([int(q['anonymous_cluster_ordinal']) for q in g]==list(range(1,int(x['clusters'])+1)),'cluster ordinal')
 n=np.array([int(q['denominator'])for q in g]);d=np.array([float(q['difference_sum'])for q in g]);u=float(g[0]['unit_multiplier'])
 check(np.all((n==0)|(n>=3))and np.all(np.isfinite(d)),'sparse or invalid cluster aggregate')
 check(int(x['seed'])==18471 and int(x['replicates'])==10000,'bootstrap settings')
 ix=np.random.default_rng(int(x['seed'])).integers(0,len(g),(int(x['replicates']),len(g)))
 dd=n[ix].sum(1);num=d[ix].sum(1);ok=dd>0;ci=np.quantile(u*num[ok]/dd[ok],[.025,.975])
 eq([n.sum(),u*d.sum()/n.sum(),*ci],[float(x[q])for q in ('denominator','difference','ci95_lower','ci95_upper')],str(k(x)))
check(private==4,'withheld UKHSA MARE CI count')
s=read('aggregates/coverage/supplementary_claims_summary.csv')
S={(x['group'],x['metric']):float(x['value'])for x in s}
check(len(S)==len(s)==805,'summary duplicate/size')
def v(g,m):return S[g,m]
def q(g,metrics,values):eq([v(g,m) for m in metrics.split()],values,g)
q('NCHS_separate_suppression','disclosed withheld old_correct10 joint_correct10 joint_withheld_returns full_slot_extension_withheld_returns',[53,4,50,52,0,1])
r=read('aggregates/report_sufficient_statistics.csv')
miss={x['report']:int(x['n_disclosed'])-int(x['original_returned']) for x in r if x['cohort']=='later_551_581' and int(x['n_disclosed'])!=int(x['original_returned'])}
check(miss=={'555':1,'558':5,'562':2,'564':2,'575':8},'later missing report-level')
for rep,m in miss.items():eq(v('NCHS_later_missing','report_'+rep),m,'missing count corroboration')
gain={x['report']:int(x['joint_minus_original_within10_gain'])for x in r if x['cohort']=='original_351_400'and int(x['joint_minus_original_within10_gain'])>0}
check(gain=={'365':1,'378':2,'379':11,'393':1},'early report contribution')
q('NCHS_original','reports_screened figures_screened eligible_charts eligible_reports disclosed withheld',[50,208,126,41,1326,1])
q('NCHS_later','reports_screened figures_screened eligible_charts eligible_reports disclosed withheld',[31,129,100,29,1002,1])
q('OECD','screened eligible disclosed matched missing extra',[24,6,442,307,135,104])
eq(v('OECD','matched')+v('OECD','missing'),v('OECD','disclosed'),'OECD scope')
q('Scotland','numbered_occurrences duplicate_displays unique_candidates eligible lines horizontal_outside_scope withheld missed displayed_zero_missed',[95,20,75,43,30,2,3,28,10])
eq(v('Scotland','eligible')+v('Scotland','lines')+v('Scotland','horizontal_outside_scope'),75,'Scotland scope')
q('Canada','monthly_issues articles_screened figure_links eligible eligible_articles disclosed matched missed',[24,46,122,19,12,336,318,18])
for m in ('ok_10','ok_5'):q('Canada_paired_article_clusters',f'{m}_all_zero_delta_clusters {m}_net_count {m}_ci_0 {m}_ci_1',[12,0,0,0])
q('Wales','structural_candidates potential_positions scorable_chart scorable_positions unscored_positions',[5,65,1,10,55])
q('HSE','interactive_charts static_figures eligible_charts vertical horizontal all_slots confirmed_numeric not_scored_reference_status unconfirmed_numeric nonnumeric rounded_zero detected_marks_reported',[177,12,104,91,13,1009,988,21,8,13,8,945])
q('HSE_full_mark_pair','identical_tick_joint_marks_including_null',[945])
for g,n,cs in [('main',988,[876,912,912]),('sensitivity_A',919,[823,852,852]),('sensitivity_B',985,[873,909,909])]:
 for arm,c in zip(('original','tick_only','joint'),cs):q('HSE_'+g+'_'+arm,'N correct10',[n,c])
q('HSE_main_original','returned unlocalized located_no_value common_nonzero zero_n zero_issued',[925,53,10,925,8,0])
eq(925+53+10,988,'missing accounting')
q('UKHSA','screened structural not_scored scored_figures verified_positions repeat_positions unique_targets mixed_unit_figures mixed_unit_figures_positions unit_conflicts percent_label_count_axis count_label_percent_axis marks_reported in_target_bands outside_target_bands outside_other_year outside_other_identifiable outside_unclassified',[254,65,13,52,412,5,407,12,49,29,24,5,1003,401,602,441,82,79])
eq(412-5,407,'deduplication')
for arm,c10,c5,c1,c412 in [('old',333,310,174,337),('joint_ticks_only',336,319,228,340),('joint',335,318,244,339)]:
 q('UKHSA_primary_unique407_'+arm,'n h10 h5 h1 common_n no_detection missing_consensus',[407,c10,c5,c1,359,11,36])
 q('UKHSA_sensitivity_all412_'+arm,'n h10',[412,c412])
 q('UKHSA_end_relation=count_axis_percent_end_'+arm,'n h10',[24,10])
 q('UKHSA_end_relation=percent_axis_count_end_'+arm,'n h10',[5,5])
 q('UKHSA_mark_census_'+arm,'outside_target_band_unclassified outside_target_original_bar_lane outside_target_other_year_bar_lane target_lane',[79,82,441,401])
q('UKHSA_primary_unique407_joint','wrong_unit',[1])
for y,n,c in [('2024',220,212),('2026',116,114)]:
 q('OECD_geometry_'+y+'_cc_joint','N within10',[n,c])
 q('OECD_geometry_'+y+'_series_joint','N within10',[n,c])
q('HUS_whitespace_0.5','TP FN FP truth_n',[6,0,2,6])
q('HUS_local_pair_0.5','TP FN FP truth_n',[5,1,3,6])
for a_name in ('whitespace','local_pair'):q('HUS_'+a_name+'_joint','n correct10 correct5 extras',[44,40,40,8])
q('synthetic_signed_strip','nonzero correct_nonzero blank_or_withheld unsafe_blank_emissions',[1344,1325,384,9])
check(9/384>.02,'signed stripe safety gate')
q('synthetic_status_height','n_value n_blank n_correct unsafe_count',[3072,2048,2494,7])
q('synthetic_status_candidate','n_value n_blank n_correct unsafe_count',[3072,2048,2733,83])
eq(100*(2733-2494)/3072,v('synthetic_status_paired_height','correct_difference_pp'),'synthetic status paired delta')
check(83/2048>.02,'status safety gate')
q('ONS_gate','bulletins figures eligible_bar_charts',[3,14,0])
for arm in ('original','tick_only','joint_scale'):q('private_sample_replay_'+arm,'disclosed returned correct5 correct10 withheld withheld_return unmatched_extra exact_position_match exact_prediction_match',[9,9,9,9,0,0,0,1,1])
probes=read('sources/current_source_probe_status.csv');check(len(probes)==4 and all(x['attempt_status']=='HTTPError'and x['current_hash_equal']=='not_verified'for x in probes),'live source access receipt')
finger=read('sources/coverage_source_fingerprints.csv')
check(len({x['archive_record'] for x in finger})==len(finger),'fingerprint uniqueness')
check(all(x['distributed']=='no'and re.fullmatch('[0-9a-f]{64}',x['sha256']) for x in finger),'fingerprints')
print(f'PASS | {checks} added checks | 31 aggregate bootstrap CIs independently recomputed; 4 sparse UKHSA MARE clusters remain private; supplementary counts and arithmetic verified')
print('No public end-to-end reproduction; Fig 4 exact marginal curve is covered separately; no raw reader implementation in this archive.')


