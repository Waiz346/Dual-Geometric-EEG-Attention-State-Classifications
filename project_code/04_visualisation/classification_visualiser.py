"""Offline Chapter 3 process illustration from saved, held-out predictions.

No model fitting, synthetic EEG, score alteration or prediction reconstruction.
Native 32-D distances drive decisions; a post-hoc PCA is for display only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

CLASSES=['Focused','Unfocused','Drowsy']
BANDS=['Delta','Theta','Alpha','Beta']
COLORS=['#2374ab','#2a986a','#c34b59']

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare_payload(run_dir, record_id=None):
    run_dir=Path(run_dir)
    metrics=json.loads((run_dir/'metrics.json').read_text(encoding='utf-8'))
    protocol=run_dir.parents[3]
    manifest=json.loads((protocol/'manifest.json').read_text(encoding='utf-8'))
    if metrics['signature'] != manifest['signature']:
        raise ValueError('Run and manifest signatures differ')
    with np.load(run_dir/'predictions.npz',allow_pickle=False) as z:
        data={key:z[key] for key in z.files}
    n=len(data['y'])
    if n != metrics['n_test_windows']:
        raise ValueError('Incomplete prediction archive')
    for key in ['embeddings','prototypes','probabilities','distances','entropy','standardized_log_variance']:
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Non-finite saved {key}')
    if data['embeddings'].shape != (n,32) or data['standardized_log_variance'].shape != (n,28):
        raise ValueError('Expected 32-D embeddings and four bands of seven amplitude coordinates')
    logits=data['logits']-data['logits'].max(axis=1,keepdims=True)
    probability=np.exp(logits); probability/=probability.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(data['probabilities'],probability,rtol=1e-5,atol=1e-6)
    np.testing.assert_array_equal(data['raw'],data['probabilities'].argmax(axis=1))
    np.testing.assert_array_equal(data['raw'],data['distances'].argmin(axis=1))
    np.testing.assert_allclose(data['entropy'],-(probability*np.log(np.maximum(probability,1e-30))).sum(axis=1),atol=1e-5)
    records=sorted(np.unique(data['record_id']).tolist())
    record_id=records[0] if record_id is None else record_id
    if record_id not in records:
        raise ValueError(f'Record {record_id} not present; available {records}')
    # Deterministic post-hoc display projection. It never enters the classifier.
    mean=data['embeddings'].mean(axis=0)
    _,singular,vt=np.linalg.svd(data['embeddings']-mean,full_matrices=False)
    basis=vt[:2].T.copy()
    for col in range(2):
        if basis[np.abs(basis[:,col]).argmax(),col]<0:
            basis[:,col]*=-1
    indices=np.flatnonzero(data['record_id']==record_id)
    indices=indices[np.argsort(data['start_sample'][indices],kind='stable')]
    fs=manifest['config']['fs']; step=round(fs*manifest['config']['step_sec'])
    starts=data['start_sample'][indices]
    breaks=np.r_[True,np.diff(starts)!=step]
    segments=np.cumsum(breaks)-1
    amp=data['standardized_log_variance'][indices].reshape(-1,4,7).mean(axis=2)
    change=np.zeros_like(amp)
    confidence_change=np.zeros(len(indices))
    for i in range(len(indices)):
        past=max(0,i-4)
        while segments[past]!=segments[i]:
            past+=1
        if past<i:
            change[i]=amp[i]-amp[past:i].mean(axis=0)
            confidence_change[i]=data['probabilities'][indices[i]].max()-data['probabilities'][indices[i-1]].max()
    payload=dict(classes=CLASSES,bands=BANDS,colors=COLORS,record=record_id,
        subject=metrics['held_out_subject'],seed=metrics['seed'],model=metrics['model_name'],
        condition=metrics['condition'],smoke=metrics['smoke'],signature=metrics['signature'],
        source_code_sha256=manifest['code_sha256'],source_run=str(run_dir.resolve()),
        scope='Saved held-out fit illustration; does not establish full-study performance',
        projection='Post-hoc PCA of saved 32-D held-out embeddings; for display only; distances are not preserved',
        projection_explained_fraction=float((singular[:2]**2).sum()/max((singular**2).sum(),1e-30)),
        prototypes_2d=((data['prototypes']-mean)@basis).tolist(),
        xy=((data['embeddings'][indices]-mean)@basis).tolist(),
        time=(data['centre_sec'][indices]/60).tolist(),
        start=(starts/fs).tolist(),end=(data['end_sample'][indices]/fs).tolist(),
        y=data['y'][indices].tolist(),raw=data['raw'][indices].tolist(),
        causal=data['causal_smoothed'][indices].tolist(),retro=data['retrospective_smoothed'][indices].tolist(),
        probability=data['probabilities'][indices].tolist(),distance=data['distances'][indices].tolist(),
        entropy=data['entropy'][indices].tolist(),attention=data['attention'][indices].tolist(),
        amplitude=amp.tolist(),change=change.tolist(),segment=segments.tolist(),confidence_change=confidence_change.tolist(),
        recent_change_rule='Current band mean minus up to four preceding consecutive windows; resets at gaps',
        feature_label='Mean across seven storage channels of standardized log variance; not raw spectral power',
        prediction_archive_sha256=file_hash(run_dir/'predictions.npz'),
        metrics_sha256=file_hash(run_dir/'metrics.json'),visualizer_sha256=file_hash(__file__))
    return payload

HTML=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EEG classification process</title><style>
body{margin:0;background:#f4f6f8;color:#142b3c;font:16px system-ui,sans-serif}main{max-width:1180px;margin:22px auto;padding:0 22px}h1{font-size:29px;margin:0 0 8px}h2{font-size:18px;margin:8px 0}.sub{color:#4a6070;line-height:1.5;font-size:14px}.controls{display:flex;align-items:center;gap:14px;margin:18px 0}input{flex:1}button{background:#173d57;color:white;border:0;border-radius:5px;padding:10px 18px;cursor:pointer}.grid{display:grid;grid-template-columns:1.1fr 1fr;gap:18px}.panel{background:white;padding:18px;border:1px solid #d7e0e5;border-radius:8px}canvas{width:100%;height:280px}.small{height:160px}.states{display:flex;gap:22px;flex-wrap:wrap;font-size:18px;margin:12px 0}.states strong{display:block}.note{background:#e6eef4;padding:12px;line-height:1.5;font-size:14px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:9px;text-align:right;border-bottom:1px solid #dce3e8}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;padding:15px 0}a{color:#155a83}@media(max-width:760px){.grid{grid-template-columns:1fr}}
</style><main><h1>EEG classification process</h1><div id="meta" class="sub"></div><p class="note">An explanatory view of one saved held-out recording. The model uses native 32-dimensional distances. The 2D PCA display does not preserve that geometry. Feature changes and gate weights describe model inputs and operations; they do not prove the physiological cause of a decision.</p>
<div class="controls"><button id="play">Play</button><button id="reset">Start</button><input aria-label="Window in recording" id="slider" type="range" min="0" value="0"><label>Speed <select id="speed"><option value="1000">1 window/s</option><option value="250" selected>4 windows/s</option><option value="100">10 windows/s</option></select></label></div><div id="clock" class="sub"></div>
<div class="states"><div>Raw model prediction<strong id="pred"></strong></div><div>Protocol-derived label<strong id="truth"></strong></div><div>Decision agreement<strong id="match"></strong></div></div>
<div class="grid"><section class="panel"><h2>Projected trajectory and class prototypes</h2><canvas id="trajectory"></canvas><div class="sub">Coloured stars are projected prototypes. The line shows recent windows within the current uninterrupted interval. The nearest class is determined by the original distances, not by this plot.</div></section>
<section class="panel"><h2>Native prototype distance and model probability</h2><table><thead><tr><th>Class</th><th>Distance</th><th>Probability</th></tr></thead><tbody id="scores"></tbody></table><canvas class="small" id="probability"></canvas><div id="confidence" class="sub"></div><p id="reason" class="sub"></p></section>
<section class="panel"><h2>Band-feature values and recent changes</h2><canvas id="features"></canvas><div class="sub">Solid: standardized log-variance mean across seven channels. Pale: change from up to four preceding windows. These values are not raw power or validated feature attribution.</div><p id="change" class="sub"></p></section>
<section class="panel"><h2>Decision timeline</h2><canvas id="timeline"></canvas><div id="smooth" class="sub"></div><p class="sub">Protocol and predictions are shown separately. Gaps are excluded intervals. Retrospective smoothing uses future predictions and is only an offline comparator. Probabilities and distances above always describe the raw model.</p></section></div>
<details><summary>Provenance and interpretation limits</summary><pre id="provenance" style="white-space:pre-wrap;font-size:12px"></pre></details></main><script>
const D=__DATA__;let i=0,timer=null;const el=id=>document.getElementById(id);const names=D.classes,col=D.colors;el('slider').max=D.y.length-1;
el('meta').textContent=`Participant ${D.subject} · Record ${D.record} · Seed ${D.seed} · ${D.model} · ${D.condition}${D.smoke?' · EXECUTION CHECK ONLY':''}`;
el('provenance').textContent=JSON.stringify({scope:D.scope,source:D.source_run,signature:D.signature,source_code_sha256:D.source_code_sha256,predictions_sha256:D.prediction_archive_sha256,projection:D.projection,projection_explained_fraction:D.projection_explained_fraction,window_note:'15-second windows are available only at their end; centre time is a display coordinate',feature_note:D.feature_label},null,2);
function ctx(id){const c=el(id),r=c.getBoundingClientRect();c.width=r.width*2;c.height=r.height*2;const x=c.getContext('2d');x.scale(2,2);x.font='12px system-ui';return [x,r.width,r.height]}
function draw(){el('slider').value=i;const p=D.raw[i],y=D.y[i];el('pred').textContent=names[p];el('pred').style.color=col[p];el('truth').textContent=names[y];el('truth').style.color=col[y];el('match').textContent=p===y?'Match':'Mismatch';el('clock').textContent=`Window ${i+1} / ${D.y.length} · EEG ${D.start[i].toFixed(1)}–${D.end[i].toFixed(1)} s · Centre ${D.time[i].toFixed(2)} min · Available at ${D.end[i].toFixed(1)} s (time-compressed playback)`;
el('scores').innerHTML=names.map((n,j)=>`<tr><td style="color:${col[j]}">${n}</td><td>${D.distance[i][j].toFixed(4)}</td><td>${(D.probability[i][j]*100).toFixed(1)}%</td></tr>`).join('');
el('confidence').textContent=`Predictive entropy ${D.entropy[i].toFixed(3)} nats (range 0–${Math.log(3).toFixed(3)}). Top-probability change since previous window: ${(D.confidence_change[i]*100).toFixed(2)} percentage points (reset at gaps). Model probabilities are not calibrated certainty.`;
el('reason').textContent=`Decision rule: ${names[p]} has the smallest native distance. Gate weights: covariance ${D.attention[i][0].toFixed(3)}, amplitude ${D.attention[i][1].toFixed(3)}.`;
let b=D.change[i].map(Math.abs).indexOf(Math.max(...D.change[i].map(Math.abs)));el('change').textContent=`Largest absolute recent band change: ${D.bands[b]}, ${D.change[i][b].toFixed(3)} standardized units. Descriptive association only.`;
el('smooth').textContent=`Current labels — raw: ${names[p]}; causal: ${names[D.causal[i]]}; retrospective (uses future): ${names[D.retro[i]]}.`;
{let [x,w,h]=ctx('trajectory');let all=D.xy.concat(D.prototypes_2d),xs=all.map(a=>a[0]),ys=all.map(a=>a[1]);let lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)];let point=a=>[35+(a[0]-lo[0])/(hi[0]-lo[0]||1)*(w-70),h-30-(a[1]-lo[1])/(hi[1]-lo[1]||1)*(h-60)];x.strokeStyle='#ccd8df';x.strokeRect(30,15,w-50,h-40);x.fillStyle='#546776';x.fillText('PC 1',w/2,h-2);x.fillText('PC 2',3,13);let start=Math.max(0,i-50);while(D.segment[start]!==D.segment[i])start++;x.beginPath();for(let k=start;k<=i;k++){let a=point(D.xy[k]);k===start?x.moveTo(...a):x.lineTo(...a)}x.strokeStyle='#687e91';x.stroke();D.prototypes_2d.forEach((a,j)=>{let [u,v]=point(a);x.fillStyle=col[j];x.font='23px system-ui';x.fillText('★',u-10,v+8);x.font='11px system-ui';x.fillText(names[j],Math.min(w-65,Math.max(4,u+10)),Math.max(13,v-8))});let a=point(D.xy[i]);x.beginPath();x.arc(...a,6,0,Math.PI*2);x.fillStyle=col[p];x.fill();}
{let[x,w,h]=ctx('probability');D.probability[i].forEach((v,j)=>{let yy=20+j*40;x.fillStyle=col[j];x.fillRect(90,yy,v*(w-115),20);x.fillStyle='#142b3c';x.fillText(names[j],0,yy+15)})}
{let[x,w,h]=ctx('features'),v=D.amplitude[i],d=D.change[i],max=Math.max(1,...v.map(Math.abs),...d.map(Math.abs)),mid=h/2,scale=(h/2-40)/max;x.strokeStyle='#adbcc8';x.beginPath();x.moveTo(15,mid);x.lineTo(w-10,mid);x.stroke();v.forEach((q,j)=>{let xx=30+j*(w-30)/4,bw=(w-45)/10;x.fillStyle='#367a9e';x.fillRect(xx,Math.min(mid,mid-q*scale),bw,Math.abs(q*scale));x.fillStyle='#adcbd8';x.fillRect(xx+bw+2,Math.min(mid,mid-d[j]*scale),bw,Math.abs(d[j]*scale));x.fillStyle='#142b3c';x.fillText(D.bands[j],xx,h-15);x.fillText(q.toFixed(2),xx,Math.max(16,mid-q*scale-5))});x.fillStyle='#546776';x.fillText(`±${max.toFixed(2)} standardized units`,15,14)}
{let[x,w,h]=ctx('timeline'),lo=D.time[0],hi=D.time.at(-1),xx=t=>65+(t-lo)/(hi-lo||1)*(w-85);[['Protocol',D.y],['Raw',D.raw],['Causal',D.causal],['Retro',D.retro]].forEach(([n,a],j)=>{let yy=35+j*48;x.fillStyle='#142b3c';x.fillText(n,0,yy+8);for(let k=0;k<=i;k++){x.fillStyle=col[a[k]];let width=k<i&&D.segment[k]===D.segment[k+1]?Math.max(1,xx(D.time[k+1])-xx(D.time[k])):2;x.fillRect(xx(D.time[k]),yy-9,width,20)}});x.strokeStyle='#142b3c';x.beginPath();x.moveTo(xx(D.time[i]),18);x.lineTo(xx(D.time[i]),220);x.stroke();x.fillText(`${lo.toFixed(1)} min`,65,h-12);x.fillText(`${hi.toFixed(1)} min`,w-65,h-12)}
}
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}function play(){stop();el('play').textContent='Pause';timer=setInterval(()=>{if(i>=D.y.length-1){stop();return}i++;draw()},Number(el('speed').value))}el('play').onclick=()=>timer?stop():play();el('reset').onclick=()=>{stop();i=0;draw()};el('slider').oninput=e=>{stop();i=Number(e.target.value);draw()};el('speed').onchange=()=>{if(timer)play()};window.onresize=draw;draw();
</script></html>'''

def render_video(d,path,max_frames=0,fps=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
    n=len(d['y']);frames=np.arange(n) if not max_frames else np.unique(np.linspace(0,n-1,min(n,max_frames),dtype=int))
    fig=plt.figure(figsize=(14,8),facecolor='white')
    grid=fig.add_gridspec(2,3,left=.055,right=.97,bottom=.17,top=.80,wspace=.40,hspace=.65)
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[0,2]),
          fig.add_subplot(grid[1,:2]),fig.add_subplot(grid[1,2])]
    xy=np.asarray(d['xy']);proto=np.asarray(d['prototypes_2d']);allxy=np.vstack([xy,proto]);lo=allxy.min(axis=0);hi=allxy.max(axis=0);pad=np.maximum((hi-lo)*.12,.01)
    times=np.asarray(d['time']);segments=np.asarray(d['segment'])
    ends=np.r_[times[1:],times[-1]+.02]
    ends[np.r_[np.diff(segments)!=0,True]]=times[np.r_[np.diff(segments)!=0,True]]+.02
    feature_max=max(1.,float(np.abs(d['amplitude']).max()),float(np.abs(d['change']).max()))*1.15
    distance_max=float(np.max(d['distance']))*1.1
    head=fig.text(.055,.96,'',fontsize=16,weight='bold');sub=fig.text(.055,.91,'',fontsize=11)
    reason=fig.text(.055,.865,'',fontsize=10)
    foot=fig.text(.055,.018,'2D display only; native 32D distances decide the class. Band changes and gates are descriptive, not causal.',fontsize=10)
    writer=FFMpegWriter(fps=fps,codec='libx264',extra_args=['-pix_fmt','yuv420p','-crf','22'],metadata={'title':'EEG classification process'})
    with writer.saving(fig,str(path),dpi=100):
        for position,i in enumerate(frames):
            for ax in axes: ax.clear()
            p=d['raw'][i];y=d['y'][i]
            head.set_text(f'Participant {d["subject"]} | record {d["record"]} | {d["model"]} | {d["condition"]}')
            sub.set_text(f'Window {i+1}/{n}; EEG {d["start"][i]:.0f}–{d["end"][i]:.0f} s; available at end | Prediction: {CLASSES[p]} | Protocol: {CLASSES[y]}'+
                         (' | SMOKE CHECK' if d['smoke'] else ' | Saved-fit illustration')+(' | SAMPLED PREVIEW' if max_frames and n>max_frames else ''))
            reason.set_text(f'Nearest native prototype: {CLASSES[p]}. Top-probability change from previous window: {100*d["confidence_change"][i]:+.2f} percentage points (reset at gaps).')
            ax=axes[0];first=max(0,i-50)
            while d['segment'][first]!=d['segment'][i]:first+=1
            ax.plot(xy[first:i+1,0],xy[first:i+1,1],color='#8197a7',lw=1)
            for j in range(3):ax.scatter(*proto[j],marker='*',s=150,color=COLORS[j],label=CLASSES[j])
            ax.scatter(*xy[i],s=65,color=COLORS[p]);ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),xlabel='Display PC 1',ylabel='Display PC 2',title='2D trajectory and prototypes');ax.legend(fontsize=7)
            axes[1].bar(CLASSES,d['distance'][i],color=COLORS);axes[1].set(ylim=(0,distance_max),title='Native prototype distances',ylabel='Unsquared model distance');axes[1].tick_params(axis='x',labelsize=9)
            axes[2].bar(CLASSES,d['probability'][i],color=COLORS);axes[2].set(ylim=(0,1),title=f'Probabilities | entropy {d["entropy"][i]:.3f}',ylabel='Model probability');axes[2].tick_params(axis='x',labelsize=9)
            ax=axes[3]
            for j,(name,key) in enumerate([('Protocol','y'),('Raw','raw'),('Causal','causal'),('Retro','retro')]):
                lines=np.stack([np.column_stack([times[:i+1],np.full(i+1,3-j)]),np.column_stack([ends[:i+1],np.full(i+1,3-j)])],axis=1)
                ax.add_collection(LineCollection(lines,colors=[COLORS[v] for v in d[key][:i+1]],linewidths=5))
            ax.set(xlim=(times[0],times[-1]+.05),ylim=(-.5,3.5),yticks=[0,1,2,3],yticklabels=['Retro','Causal','Raw','Protocol'],xlabel='Recording time (min)',title='Labels shown separately; retrospective rule uses future predictions')
            ax.axvline(times[i],color='#172c40',lw=.8)
            ax=axes[4];x=np.arange(4);ax.bar(x-.18,d['amplitude'][i],.36,color='#367a9e',label='Band value');ax.bar(x+.18,d['change'][i],.36,color='#adcbd8',label='Recent change');ax.axhline(0,color='gray',lw=.6);ax.set(ylim=(-feature_max,feature_max),xticks=x,xticklabels=BANDS,title='Standardized log variance',ylabel='Channel mean (standardized units)');ax.legend(fontsize=8)
            j=int(np.argmax(np.abs(d['change'][i])));ax.text(.5,-.36,f'Largest recent change: {BANDS[j]} {d["change"][i][j]:+.2f}\nGates: covariance {d["attention"][i][0]:.2f}; amplitude {d["attention"][i][1]:.2f}',transform=ax.transAxes,ha='center',fontsize=9)
            writer.grab_frame()
            if position==len(frames)//2:fig.savefig(path.with_suffix('.png'),dpi=120)
    plt.close(fig)
    return len(frames)

def export_run(run_dir,output=None,record_id=None,max_frames=0,video=True):
    d=prepare_payload(run_dir,record_id)
    output=Path(output) if output else Path(run_dir)/'classification_process'
    output.mkdir(parents=True,exist_ok=True)
    stem=f'record_{d["record"]}'
    (output/f'{stem}.html').write_text(HTML.replace('__DATA__',json.dumps(d,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')
    (output/f'{stem}.json').write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
    frames=render_video(d,output/f'{stem}.mp4',max_frames) if video else 0
    audit=dict(source_run=d['source_run'],source_signature=d['signature'],record=d['record'],windows=len(d['y']),
        video_frames=frames,video_sampled=bool(max_frames and max_frames<len(d['y'])),fps=6,
        visualizer_sha256=d['visualizer_sha256'],prediction_archive_sha256=d['prediction_archive_sha256'],
        html_contains_all_windows=True,projection=d['projection'],no_metrics_recomputed=True)
    (output/'visualization_manifest.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(f'Classification process exported: {output}',flush=True)
    return output

def export_protocol(protocol,max_frames=0):
    """Predetermined representative: first participant/seed/record, per condition.

    Prefer fused Poincare if selected. No choice depends on observed performance.
    HTML retains every successive scored window; definitive videos do likewise.
    """
    protocol=Path(protocol); outputs=[]
    for condition in ['zero_calibration','calibrated']:
        candidates=sorted((protocol/condition/'fused_poincare').glob('seed_*/subject_*/metrics.json'))
        if not candidates:candidates=sorted((protocol/condition).glob('*/seed_*/subject_*/metrics.json'))
        if candidates:
            run=candidates[0].parent
            outputs.append(str(export_run(run,protocol/'classification_process'/condition,max_frames=max_frames)))
    (protocol/'classification_visualizations.json').write_text(json.dumps(dict(outputs=outputs,selection='First ordered available seed, participant and record; fused Poincare preferred; no outcome selection'),indent=2),encoding='utf-8')
    return outputs

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--record',type=int)
    parser.add_argument('--max-frames',type=int,default=0,help='0 exports every window; positive values make a labelled sampled preview')
    parser.add_argument('--html-only',action='store_true')
    args=parser.parse_args()
    if args.max_frames<0:parser.error('--max-frames must be nonnegative')
    export_run(args.run_dir,args.output,args.record,args.max_frames,not args.html_only)
