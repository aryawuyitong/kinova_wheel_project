"""Export measured development-repair figures from saved states and actions only."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

METHODS=('PPO_learned_filter','CFM_learned_filter')
CASE='fresh_combined_1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='ascii'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='ascii').splitlines() if line.strip()]


def decision_group(name):
    if name=='learned_candidate':return 'Learned target'
    if name in ('classical_advance','classical_advance_priority'):return 'Classical advance'
    if name.startswith('terminal_'):return 'Terminal hold'
    if name in ('ppo_full','ppo_half'):return 'Native/half proposal'
    return 'Alignment/other'


def export_plots(root,output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import verify_action_target_horizon as horizon
    root,output=Path(root).resolve(),Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    summary=read(root/'advance_repair_comparison.json')
    if summary['evaluation_role']!='development_repair' or summary['held_out_test'] is not False:
        raise ValueError('Development repair plots must not be labeled as an independent test')
    sources=[root/'advance_repair_comparison.json'];traces={}
    for method in METHODS:
        for variant,run in (('reference',root/'source_reference'/method),('repair',root/'cases'/CASE/'rollouts'/method)):
            frames=[r for r in rows(run/'rollout.jsonl') if r.get('event')=='frame']
            actions=rows(run/'filter_actions.jsonl');raw=horizon.physics_rows(run)
            if [f['step'] for f in frames]!=list(range(111)) or [a['control'] for a in actions]!=list(range(1,111)):
                raise ValueError('Incorrect saved development state/action coverage')
            force=[math.sqrt(sum(v*v for v in r[21:24])) for r in raw]
            traces[method,variant]=(frames,actions,[max(force[k:k+10]) for k in range(0,1100,10)])
            sources += [run/'rollout.jsonl',run/'filter_actions.jsonl',run/'measurements/evaluation/manifest.json']
            sources += sorted((run/'measurements/evaluation').glob('chunk_*.npy'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.dpi':150,'savefig.dpi':180,'pdf.fonttype':42,'ps.fonttype':42})
    products=[]
    def save(fig,stem):
        for suffix in ('png','pdf'):
            path=output/(stem+'.'+suffix);fig.savefig(path,bbox_inches='tight',facecolor='white')
            products.append({'path':path.name,'sha256':digest(path)})
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11.7,7.2),sharex=True)
    fig.suptitle('Classical-first ADVANCE: exposed-start development comparison',x=.07,ha='left',y=.995,fontsize=14,weight='bold')
    styles={'reference':('#677784','--','Original R2'),'repair':('#00796f','-','ADVANCE repair')}
    for col,method in enumerate(METHODS):
        axes[0,col].set_title(method.split('_')[0]+' proposer',weight='bold')
        for variant in ('reference','repair'):
            frames,actions,force=traces[method,variant];color,style,label=styles[variant]
            native=summary['methods'][method][variant]['native_success_at_end']
            axes[0,col].plot(range(111),[f['worst_depth_mm'] for f in frames],color=color,linestyle=style,linewidth=1.6,
                             label=label+(' | inserted' if native else ' | incomplete'))
            axes[1,col].plot(range(1,111),force,color=color,linestyle=style,linewidth=1.5,label=label)
        axes[0,col].axhline(8,color='#b1955d',linestyle=':',linewidth=1,label='8 mm depth criterion')
        axes[0,col].set_ylabel('Worst-hole axial error (mm)')
        axes[1,col].set_ylabel('Peak hub net force per control (N)');axes[1,col].set_xlabel('Control step (20 Hz)')
        axes[0,col].legend(frameon=False,fontsize=8);axes[1,col].legend(frameon=False,fontsize=8)
        for axis in axes[:,col]:
            axis.grid(axis='y',color='#e0e6e9');axis.set_xlim(0,111)
            axis.axvline(43.5,color='#ad6940',linestyle=':',linewidth=1)
        axes[0,col].text(.02,.06,'Controls 1-43: unchanged prefix',transform=axes[0,col].transAxes,color='#74533f',fontsize=8,
                         bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':2})
        maximum=max(max(traces[method,v][2]) for v in ('reference','repair'))
        axes[1,col].set_ylim(0,max(1.,maximum*1.08))
    fig.text(.07,.015,'Same previously exposed initial condition, frozen models and 110-control budget. This is DEVELOPMENT evidence.\n'
             'Force is independently recomputed from saved 200 Hz components. Insertion requires the complete native predicate, not depth alone.',fontsize=9,color='#43515c')
    fig.tight_layout(rect=(.01,.08,1,.96));save(fig,'advance_repair_progress_and_force')

    groups=('Learned target','Classical advance','Native/half proposal','Terminal hold','Alignment/other')
    colors={'Learned target':'#365eb5','Classical advance':'#00796f','Native/half proposal':'#a57227','Terminal hold':'#8056a2','Alignment/other':'#a2adb4'}
    fig,(bar,timeline)=plt.subplots(2,1,figsize=(11.7,7.4),gridspec_kw={'height_ratios':[1,1.05]})
    fig.suptitle('Where the correction is used: recorded decision allocation',x=.07,ha='left',y=.995,fontsize=14,weight='bold')
    labels=[]
    for i,(method,variant) in enumerate((m,v) for m in METHODS for v in ('reference','repair')):
        _,actions,_=traces[method,variant];label=method.split('_')[0]+' / '+('original R2' if variant=='reference' else 'ADVANCE repair');labels.append(label)
        allocated=[decision_group(a['decision']) for a in actions];left=0
        for group in groups:
            count=allocated.count(group)
            bar.barh(i,count,left=left,height=.66,color=colors[group],label=group if i==0 else None)
            if count>=6:bar.text(left+count/2,i,str(count),ha='center',va='center',color='white' if group!='Alignment/other' else '#243746',fontsize=9)
            left+=count
        start=0
        for end in range(1,len(allocated)+1):
            if end==len(allocated) or allocated[end]!=allocated[start]:
                timeline.broken_barh([(start+.5,end-start)],(i-.3,.6),facecolors=colors[allocated[start]])
                start=end
    bar.set_yticks(range(4),labels);bar.invert_yaxis();bar.set_xlim(0,110);bar.set_xlabel('Executed controls (total 110 per rollout)')
    bar.legend(loc='upper center',bbox_to_anchor=(.5,1.25),ncol=5,frameon=False,fontsize=8)
    timeline.set_yticks(range(4),labels);timeline.set_ylim(3.55,-.55);timeline.set_xlim(.5,110.5);timeline.set_xlabel('Control step')
    timeline.axvline(43.5,color='#ad6940',linestyle=':',linewidth=1.3)
    for axis in (bar,timeline):axis.spines['left'].set_visible(False);axis.tick_params(axis='y',length=0)
    fig.text(.07,.015,'The learned action target is still evaluated at all 110 controls in each repair rollout. Counts show executed choices, not network-call counts.\n'
             'Only ADVANCE arbitration changes; this comparison does not establish minimal intervention or an independent final-test success rate.',fontsize=9,color='#43515c')
    fig.tight_layout(rect=(.01,.08,1,.94));save(fig,'advance_repair_arbitration_and_learning')
    manifest={'evaluation_role':'development_repair','held_out_test':False,
              'source_inputs_sha256':{p.relative_to(root).as_posix():digest(p) for p in sources},
              'products':products,'new_robot_motion_video':False,
              'scope':'Figures from frozen saved observations and decisions; no policy inference, physics or training is run by this exporter'}
    (output/'plot_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='ascii')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();result=export_plots(args.root,args.output_dir or args.root/'report_assets')
    print('ADVANCE_REPAIR_PLOTS_EXPORTED '+json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
