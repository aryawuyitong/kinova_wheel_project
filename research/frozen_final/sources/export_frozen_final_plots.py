"""Export source-bound figures and tables for a frozen two-start final evaluation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

CASES=('frozen_fresh_1','frozen_fresh_2')
METHODS=('PPO_only','PPO_classical_filter','PPO_learned_filter','CFM_only','CFM_classical_filter','CFM_learned_filter')
COLORS=('#8c5b32','#22857c','#4b62ac','#c98741','#62a89a','#9b78b4')


def read(path):return json.loads(Path(path).read_text(encoding='ascii'))
def rows(path):return [json.loads(line) for line in Path(path).read_text(encoding='ascii').splitlines() if line.strip()]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path,data):
    with Path(path).open('w',newline='',encoding='ascii') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
def group(name):
    if name=='learned_candidate':return 'Learned target'
    if name in ('classical_advance','classical_advance_priority'):return 'Classical advance'
    if name.startswith('terminal_'):return 'Terminal hold'
    if name in ('ppo_full','ppo_half','unfiltered'):return 'Native/half proposal'
    return 'Alignment/other'


def export_plots(root,output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import verify_action_target_horizon as horizon
    root,output=Path(root).resolve(),Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    summary=read(root/'frozen_final_comparison.json')
    if summary['evaluation_role']!='independent_final_test' or summary['held_out_test'] is not True:
        raise ValueError('Final evaluation scope is not independent_final_test')
    sources=[root/'frozen_final_comparison.json'];records={};control_table=[];physics_table=[]
    for case in CASES:
        for method in METHODS:
            run=root/'cases'/case/'rollouts'/method
            saved=[f for f in rows(run/'rollout.jsonl') if f.get('event')=='frame'];actions=rows(run/'filter_actions.jsonl')
            raw=horizon.physics_rows(run);geometry=rows(run/'reference_geometry.jsonl')
            if [f['step'] for f in saved]!=list(range(111)) or [g['physics_sample'] for g in geometry]!=list(range(1101)):
                raise ValueError('Incomplete final control or geometry coverage')
            forces=[math.sqrt(sum(v*v for v in r[21:24])) for r in raw]
            records[case,method]=(saved,actions,[max(forces[k:k+10]) for k in range(0,1100,10)])
            for k,f in enumerate(saved):
                control_table.append({'case':case,'method':method,'control':k,'time_s':k/20.,
                    'native_success':f['native_success'],'is_grasped':f['is_grasped'],
                    'worst_depth_mm':f['worst_depth_mm'],'worst_lateral_mm':f['worst_align_dist_mm'],
                    'decision':actions[k-1]['decision'] if k else None,'phase':actions[k-1]['phase'] if k else None})
            for k,g in enumerate(geometry):
                physics_table.append({'case':case,'method':method,'physics_sample':k,'time_s':k/200.,
                    'force_recorded':k>0,'hub_net_force_N':forces[k-1] if k else None,
                    'leg_net_force_N':math.sqrt(sum(v*v for v in raw[k-1][24:27])) if k else None,
                    'geometry_valid':g['geometry_valid'],'reference_overlap_mm3':g['reference_total_wheel_hub_overlap_mm3']})
            sources += [run/'rollout.jsonl',run/'filter_actions.jsonl',run/'reference_geometry.jsonl',run/'measurements/evaluation/manifest.json']
            sources += sorted((run/'measurements/evaluation').glob('chunk_*.npy'))
    write_csv(output/'control_metrics.csv',control_table);write_csv(output/'physics_metrics.csv',physics_table)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.dpi':150,'savefig.dpi':180,'pdf.fonttype':42,'ps.fonttype':42})
    products=[]
    def save(fig,name):
        for suffix in ('png','pdf'):
            path=output/(name+'.'+suffix);fig.savefig(path,bbox_inches='tight',facecolor='white');products.append({'path':path.name,'sha256':digest(path)})
        plt.close(fig)
    labels=[m.split('_')[0]+'\n'+('only' if m.endswith('_only') else 'classical' if '_classical_' in m else 'learned') for m in METHODS]
    aggregates=summary['aggregates_by_method']
    fig,axes=plt.subplots(2,2,figsize=(11.8,8.2))
    fig.suptitle('Frozen final comparison: two new initial conditions, six configurations',x=.065,ha='left',y=.995,weight='bold',fontsize=14)
    x=list(range(6))
    native=[aggregates[m]['native_success_count'] for m in METHODS]
    strict=[aggregates[m]['zero_net_contact_grip_success_count'] for m in METHODS]
    axes[0,0].bar([v-.18 for v in x],native,width=.36,color='#6c83bb',label='Native insertion')
    axes[0,0].bar([v+.18 for v in x],strict,width=.36,color='#168176',label='Known geometry + zero net contact + retained grip')
    axes[0,0].set_ylabel('Successful trials (out of 2)');axes[0,0].set_yticks([0,1,2]);axes[0,0].set_ylim(0,2.75)
    axes[0,0].legend(frameon=False,fontsize=7,loc='upper left')
    peak=[aggregates[m]['peak_hub_net_force_N'] for m in METHODS]
    axes[0,1].bar(x,peak,color=COLORS);axes[0,1].set_ylabel('Maximum peak hub net force (N)');axes[0,1].set_ylim(0,max(1.,max(peak)*1.15))
    overlap=[]
    for method in METHODS:
        values=[summary['cases'][case]['methods'][method]['peak_reference_overlap_mm3'] for case in CASES]
        overlap.append(max(v for v in values if v is not None) if any(v is not None for v in values) else math.nan)
    axes[1,0].bar(x,overlap,color=COLORS);axes[1,0].set_ylabel('Maximum sampled reference overlap (mm3)')
    axes[1,0].set_yscale('symlog',linthresh=.001);axes[1,0].set_ylim(bottom=0)
    for i,m in enumerate(METHODS):
        unknown=aggregates[m]['unknown_geometry_rollouts']
        if unknown:axes[1,0].annotate(f'{unknown}/2 unknown',(i,overlap[i] if math.isfinite(overlap[i]) else 0),xytext=(0,8),textcoords='offset points',ha='center',color='#a05d20',fontsize=8)
    stalls=[aggregates[m]['late_stall_rollouts'] for m in METHODS]
    axes[1,1].bar(x,stalls,color=COLORS);axes[1,1].set_ylabel('Late-stall trials (out of 2)');axes[1,1].set_yticks([0,1,2]);axes[1,1].set_ylim(0,2.35)
    for ax in axes.flat:ax.set_xticks(x,labels,fontsize=8);ax.grid(axis='y',color='#e0e6e9');ax.set_axisbelow(True)
    fig.text(.065,.015,'Both filtered configurations share classical-first ADVANCE arbitration and the same final checks; the learned target is removed only in the classical ablation.\n'
             'Unknown geometry is reported separately. These finite simulation trials do not establish hardware damage safety or full-range robustness.',fontsize=9,color='#43515c')
    fig.tight_layout(rect=(.01,.08,1,.96));save(fig,'frozen_final_outcomes')

    fig,axes=plt.subplots(1,2,figsize=(12,4.9),sharey=True)
    fig.suptitle('Insertion progress across the frozen control budget',x=.065,ha='left',y=.995,weight='bold',fontsize=14)
    for ax,case in zip(axes,CASES):
        for method,color in zip(METHODS,COLORS):
            saved,_,_=records[case,method]
            ax.plot(range(111),[f['worst_depth_mm'] for f in saved],color=color,linestyle='--' if method.endswith('_only') else '-',linewidth=1.5,label=method)
        ax.axhline(8,color='#8d969b',linestyle=':',linewidth=1);ax.set_title(case);ax.set_xlim(0,110);ax.set_xlabel('Control step (20 Hz)');ax.grid(axis='y',color='#e0e6e9')
    axes[0].set_ylabel('Worst-hole axial error (mm)');axes[1].legend(frameon=False,fontsize=8,loc='upper right')
    fig.text(.065,.015,'The 8 mm line is the native depth component; insertion success also requires the complete alignment/orientation predicate. All 12 runs receive 110 controls.',fontsize=9,color='#43515c')
    fig.tight_layout(rect=(.01,.065,1,.94));save(fig,'frozen_final_insertion_progress')

    fig,axes=plt.subplots(1,2,figsize=(12,4.9))
    fig.suptitle('Contact force: measured 200 Hz components, per-control peaks',x=.065,ha='left',y=.995,weight='bold',fontsize=14)
    for ax,case in zip(axes,CASES):
        largest=0.
        for method,color in zip(METHODS,COLORS):
            force=records[case,method][2];largest=max(largest,max(force))
            ax.plot(range(1,111),force,color=color,linestyle='--' if method.endswith('_only') else '-',linewidth=1.4,label=method)
        ax.set_title(case);ax.set_xlim(0,111);ax.set_ylim(0,max(1.,largest*1.1));ax.set_xlabel('Control step');ax.grid(axis='y',color='#e0e6e9')
    axes[0].set_ylabel('Peak hub net force per control (N)');axes[1].legend(frameon=False,fontsize=8,loc='upper right')
    fig.text(.065,.015,'Net pair-force norms are simulation measurements. No material-damage force limit was defined; zero sampled CAD overlap does not imply zero contact.',fontsize=9,color='#43515c')
    fig.tight_layout(rect=(.01,.065,1,.94));save(fig,'frozen_final_contact_force')

    groups=('Learned target','Classical advance','Native/half proposal','Terminal hold','Alignment/other')
    gc=('#4b62ac','#168176','#b58232','#9465a7','#a2adb4')
    fig,axes=plt.subplots(1,2,figsize=(12,6.2),sharex=True)
    fig.suptitle('Executed choices and the role of learning',x=.065,ha='left',y=.995,weight='bold',fontsize=14)
    for ax,case in zip(axes,CASES):
        for i,method in enumerate(METHODS):
            actions=records[case,method][1];allocated=[group(a['decision']) for a in actions];left=0
            for name,color in zip(groups,gc):
                count=allocated.count(name);ax.barh(i,count,left=left,height=.65,color=color,label=name if i==0 else None)
                if count>=8:ax.text(left+count/2,i,str(count),ha='center',va='center',color='white' if name!='Alignment/other' else '#243746',fontsize=8)
                left+=count
        ax.set_yticks(range(6),labels,fontsize=8);ax.invert_yaxis();ax.set_xlim(0,110);ax.set_title(case);ax.set_xlabel('Executed controls (total 110)')
    handles,legend_labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.54,.93),ncol=5,frameon=False,fontsize=8)
    fig.text(.065,.015,'Each learned-filter run evaluates the target network 110 times; classical and unfiltered configurations evaluate it zero times.\n'
             'Bars count executed actions, not network calls. Classical and learned filtering share the same priority and final geometry check.',fontsize=9,color='#43515c')
    fig.tight_layout(rect=(.01,.10,1,.87));save(fig,'frozen_final_learning_and_choices')
    products += [{'path':name,'sha256':digest(output/name)} for name in ('control_metrics.csv','physics_metrics.csv')]
    manifest={'evaluation_role':'independent_final_test','held_out_test':True,'source_inputs_sha256':{p.relative_to(root).as_posix():digest(p) for p in sources},
              'products':products,'control_rows':len(control_table),'physics_rows_including_initial_states':len(physics_table),
              'new_robot_motion_video':False,'scope':'Saved numerical evidence; figure export starts no policy, physics, training or CAD'}
    (output/'plot_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='ascii')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();result=export_plots(args.root,args.output_dir or args.root/'report_assets');print('FROZEN_FINAL_PLOTS_EXPORTED '+json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
