"""Render numeric exhibits using archived predictions and training traces."""
import json,csv
from pathlib import Path
import numpy as np
from collections import Counter
here=Path(__file__).resolve().parent
base=here.parent/"results"
D=base.parent/'analysis/inputs'
O=here.parent/'paper/source/plots'
O.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_text(encoding='utf8'))
j=read(base/'primary.json')
r=read(base/'results.json')
E=j['estimands']
panel=read(base/'viewer.json')
act=read(D/'cv_fold_audit.json')
m=read(base/'modalities.json')
def unpack(name):
    a=list(csv.DictReader((D/(name+'.csv')).open(encoding='utf-8-sig')))
    y=np.array([json.loads(t['vote_counts']) for t in a])
    z=np.array([json.loads(t['probabilities']) for t in a])
    assert np.allclose(z.sum(1),1,atol=1e-6)
    z=z/z.sum(1)[:,None]
    return [t['clip_id'] for t in a],np.array([t['speaker_id'] for t in a]),y,z
ids,actors,y,p=unpack('cv_oof_real')
ids2,act2,y2,s=unpack('cv_oof_shuffle')
assert ids==ids2 and np.array_equal(y,y2)
w=y.argmax(1)
u=(y==y.max(1)[:,None]).sum(1)==1
marg=np.sort(y)[:,-1]-np.sort(y)[:,-2]
alt=y.sum(1)-y.max(1)
assert u.sum()==5956 and len(ids)==6296 and (u&(alt>0)).sum()==5006
labels=['Anger','Disgust','Fear','Happiness','Neutral','Sadness']
out={}
def start():
    global a
    a=[r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,inner sep=0pt,line width=.55pt]']
def node(x,y,t,at='center',color='ink',extra=''):
    a.append(r'\node[anchor='+at+',text='+color+','+extra+'] at (%.5f,%.5f) {%s};'%(x,y,t))
def line(x,y,X,Y,style='ink!40'):
    a.append(r'\draw['+style+'] (%.5f,%.5f)--(%.5f,%.5f);'%(x,y,X,Y))
def rect(x,y,X,Y,style):
    a.append(r'\fill['+style+'] (%.5f,%.5f) rectangle (%.5f,%.5f);'%(x,y,X,Y))
def dot(x,y,color='teal',style=0,sz=.066):
    if style==1:rect(x-sz*.9,y-sz*.9,x+sz*.9,y+sz*.9,color)
    elif style==2:a.append(r'\draw[draw='+color+',fill=white,line width=.85pt] (%.5f,%.5f) circle (%.5f);'%(x,y,sz))
    else:a.append(r'\fill['+color+'] (%.5f,%.5f) circle (%.5f);'%(x,y,sz))
def head(x,y,t):node(x,y,t,'west','ink',r'font=\sffamily\small\bfseries')
def end(name):
    a.append(r'\end{tikzpicture}')
    (O/(name+'.tex')).write_text('\n'.join(a)+'\n',encoding='utf8')
def legend(x,y,t,c,i):
    dot(x,y,c,i,.075);node(x+.16,y,t,'west',c)
def num(x):return '$%+.4f$'%x
start()
pts=[r['metrics']['AV'][k]['conditional'][1] for k in ['paired','mean','shuffle']]
out['bridge']=pts
xs=[.86+6.25*(z-pts[0])/(pts[-1]-pts[0]) for z in pts]
for i,color in enumerate(['teal','rust']):
    x,X=xs[i:i+2]
    line(x,.72,X,.72,color+',line width=1.3pt')
    node((x+X)/2,1.13,'%.5f'%(pts[i+1]-pts[i]),color=color)
for x,z,lab,c,f in zip(xs,pts,['Paired','Group mean','Shuffled'],['teal','ink','rust'],[0,1,2]):
    node(x,.37,'%.5f'%z);node(x,-.02,lab,color=c,extra=r'font=\sffamily\footnotesize\bfseries')
    dot(x,.72,c,f,.093)
node(3.98,-.46,r'Conditional cross-entropy (nats)',color='graphite')
end('bridge')
# Vote counts and rank, primary held-out actors
start()
head(0,4.90,r'A\quad Number of clips')
node(.62,4.41,'Unanimous','west','graphite');rect(.24,4.32,.45,4.53,'graphite')
node(3.42,4.41,'Disagreement','west','teal');rect(3.04,4.32,3.25,4.53,'teal')
head(8.47,4.90,r'B\quad Top-1 accuracy (\%)')
xx=np.arange(8)*.86+.88;numv=np.bincount(alt[u])
for k in [0,400,800,1200]:
    ypos=3.35*k/1200+.67
    line(.47,ypos,7.5,ypos,'ink!42')
    node(.34,ypos,f'{k:,}','east')
for i,(x,v) in enumerate(zip(xx,numv)):
    h=v*3.35/1200+.67
    rect(x-.29,.67,x+.29,h,'graphite' if i==0 else 'teal')
    node(x,h+.18,f'{v:,}');node(x,.40,str(i))
node(4,-.05,'Votes outside the leading category')

choices=[marg==i for i in range(1,8)]+[marg>=8]
xx=np.arange(8)*.9+9.60
vals=np.asarray([[100*(prob[idx].argmax(1)==w[idx]).mean() for idx in choices] for prob in [p,s]])
ns=np.array([z.sum() for z in choices])
print('margin',ns,vals.round(1))
out['vote_counts']=numv.tolist();out['margin']=[ns.tolist(),vals.tolist()]
for i in [40,60,80,100]:
    ypos=.67+(i-40)*.053
    line(9.29,ypos,16.25,ypos,'ink!42')
    node(9.17,ypos,str(i)+r'\%','east')
for i,(c,f) in enumerate([('teal',0),('rust',2)]):
    yy=.67+(vals[i]-40)*.053
    for k in range(len(xx)-1):line(xx[k],yy[k],xx[k+1],yy[k+1],c+',line width=.85pt'+(',densely dashed' if i else ''))
    for x,h in zip(xx,yy):dot(x,h,c,f,.074)
for i,x in enumerate(xx):node(x,.4,str(i+1) if i<7 else '8+')
legend(10.35,4.38,'Paired','teal',0);legend(13.21,4.38,'Shuffled','rust',2)
node(12.83,-.05,'Votes separating first and second place')
end('vote_margin')
# Two complementary conditional probability matrices.
start()
cmap=['Anger','Disgust','Fear','Happy','Neutral','Sad']
def condprob(A):
    Q=A.copy().astype(float);Q[np.arange(len(w)),w]=0;Q/=Q.sum(1,keepdims=True).clip(1e-14)
    return Q
H=[]
for Q in [condprob(y),condprob(p)]:
    M=np.array([100*Q[u&(w==k)&(alt>0)].mean(0) for k in range(6)])
    H.append(M)
H=np.array(H);assert np.allclose(H.sum(2),100)
counts=[int((u&(w==k)&(alt>0)).sum()) for k in range(6)]
out['observed_predicted_alternatives']=[counts,H.tolist()]
for l in [0,1]:
    x0=8.43*l
    head(x0,6.01,[r'A\quad Viewer votes',r'B\quad Paired model'][l])
    node(x0,5.52,'Leader','west','graphite')
    for k,nm in enumerate(cmap):
        x=x0+2.06+k*1.065
        node(x,5.52,nm)
        node(x0,4.88-k*.756,nm,'west')
        for b in range(6):
            yy=4.88-b*.756;v=H[l,b,k]
            if k==b:
                node(x,yy,'---',color='graphite');continue
            val=round(98*min(v/60,1))
            rect(x-.518,yy-.363,x+.518,yy+.363,'teal!'+str(val))
            node(x,yy,f'{v:.1f}',color='white' if val>=70 else 'black')
    node(x0+4.70,.48,r'Alternative emotion (\%)')
print('matrix',counts,H.round(1))
end('heat')
# Top-1 confusion matrix plus rank changes by class
start()
head(0,5.30,r'A\quad Top-1 recall (\%)')
head(8.56,5.30,r'B\quad Errors by leading emotion')
out['recall']={}
legend(2.60,4.72,'Paired','teal',0);legend(5.00,4.72,'Shuffled','rust',2)
node(8.56,4.72,'Observed','west','graphite')
node(11.24,4.72,'Most frequent error','west','graphite')
node(16.31,4.72,'Clips','east','graphite')
for k in range(40,101,20):
    xx=2.10+(k-40)*.09;line(xx,.65,xx,4.43,'ink!42')
    node(xx,.36,str(k)+r'\%')
for i in range(6):
    idx=u&(w==i);n=idx.sum()
    yp=p[idx].argmax(1);ys=s[idx].argmax(1)
    x1=100*(yp==i).mean();x2=100*(ys==i).mean()
    y0=4.07-.61*i
    node(0,y0,labels[i],'west')
    a1=2.1+.09*(x1-40);a2=2.1+.09*(x2-40)
    line(a1,y0,a2,y0,'graphite,line width=1.0pt');dot(a2,y0,'rust',2,.077);dot(a1,y0,'teal',0,.064)
    b=np.bincount(yp,minlength=6);b[i]=0;k=b.argmax()

    node(8.56,y0,labels[i],'west');node(11.24,y0,labels[k],'west','ink')
    node(16.31,y0,f'{b[k]:,} / {n:,}','east')
    out['recall'][labels[i]]=[int(n),x1,x2,labels[k],int(b[k])]
print('recall',out['recall'])
end('classes')
# Individual out-of-fold profiles
start()
out['profiles']={}
for i,cid in enumerate(['1066_MTI_SAD_XX','1026_MTI_SAD_XX','1045_DFA_HAP_XX']):
    ix=ids.index(cid);x0=i*5.56
    vv=dict(votes=y[ix].tolist(),model=p[ix].tolist(),control=s[ix].tolist())
    out['profiles'][cid]=vv
    true=100*y[ix]/y[ix].sum();pred=np.array(vv['model'])*100
    assert np.allclose(p[ids.index(cid)]*100,pred)
    head(x0,5.36,'ABC'[i]+r'\quad Actor '+cid[:4])
    for val in [0,25,50,75]:
        h=.91+val*.046
        line(x0+.51,h,x0+5.17,h,'ink!42')
        node(x0+.40,h,str(val),'east')
    for k,name in enumerate(['Ang','Dis','Fear','Hap','Neu','Sad']):
        x=x0+.93+.76*k;node(x,.61,name)
        for v,col,dx in [(true[k],'teal',-.155),(pred[k],'rust',.155)]:
            rect(x+dx-.13,.91,x+dx+.13,.91+v*.046,col)
    node(x0+5.16,5.35,r'Share (\%)','east','graphite')
    node(x0+2.82,.17,'Emotion')
for x,c,t in [(5.38,'teal','Observed votes'),(8.72,'rust','Model probability')]:
    rect(x,-.50,x+.26,-.27,c);node(x+.40,-.39,t,'west')
end('profiles')

# Nine-epoch out-of-fold traces as saved before ensembling
start()
out['epochs']={}
for z,(field,den,title) in enumerate([('ce','total',r'A\quad Full cross-entropy (nats)'),('accuracy','n',r'B\quad Top-1 accuracy (\%)')]):
    x0=z*8.50;head(x0,5.21,title)
    F={}
    for k in ['real','shuffle','matched_prior']:
        rows=[list(v[k]['training'].values()) for v in act.values()]
        t=np.asarray([[u['history'][i][field] for row in rows for u in row] for i in range(9)])
        wt=np.asarray([u['history'][0][den] for row in rows for u in row])
        F[k]=np.average(t,axis=1,weights=wt)*(100 if z else 1)
    print('history',field,[v.round(4) for v in F.values()])
    out['epochs'][field]={k:v.tolist() for k,v in F.items()}
    lo=min(min(v) for v in F.values());hi=max(max(v) for v in F.values())
    step=.04 if not z else 1
    l=np.floor(lo/step)*step;hi=np.ceil(hi/step)*step
    y0=lambda v:.72+3.36*(v-l)/(hi-l)
    for tick in np.linspace(l,hi,5):
        yy=y0(tick);line(x0+.89,yy,x0+7.67,yy,'ink!42')
        node(x0+.77,yy,('%.2f'%tick if z==0 else '%.1f'%tick),'east')
    xx=x0+1.05+np.arange(9)*.81
    for b,xx0 in enumerate(xx):node(xx0,.42,str(b+1))
    node(x0+4.30,.02,'Epoch')
    for b,(k,lab,c,sty) in enumerate([('real','Paired','teal',0),('shuffle','Shuffled','rust',1),('matched_prior','Prior','graphite',2)]):
        legend(x0+1.4+2.18*b,4.70,lab,c,sty)
        Y=y0(F[k])
        for t in range(8):line(xx[t],Y[t],xx[t+1],Y[t+1],c+',line width=.9pt'+['',',densely dashed',',dotted'][b])
        for u0,yy in zip(xx,Y):dot(u0,yy,c,sty,.056)
end('epochs')
# Compare each target speaker with own baseline on the same images
start()
out['transfer']={}
units=[]
for corpus in ['speech','song','msp']:
    nam,sp,vy,pr=unpack(corpus+'_source_frozen_io');nam2,sp2,vv,pr2=unpack(corpus+'_random_frozen_io')
    assert nam==nam2 and np.array_equal(vy,vv)
    gap=((np.log(pr2)-np.log(pr))*vy).sum(1)/vy.sum(1)
    d=E[corpus+'_CE'];assert abs(d['mean']-gap.mean())<1e-6
    by=sorted([float(gap[sp==s0].mean()) for s0 in sorted(set(sp))])
    units+=by;out['transfer'][corpus]=[d['mean'],by]
print('transfer',out['transfer'])
l=np.floor(min(units)*10)/10;h=np.ceil(max(units)*10)/10
X=lambda z:3.09+11.05*(z-l)/(h-l)
for b in np.arange(l,h+.001,.1):
    line(X(b),.80,X(b),4.04,'ink!65,line width=.8pt' if abs(b)<.0001 else 'ink!42')
    node(X(b),.50,'$%.1f$'%(b if abs(b)>.0001 else 0.))
node(8.65,.02,'Full CE difference (nats), source-trained minus random fusion')
node(0,4.42,'Corpus (speakers)','west','graphite')
for i,k in enumerate(['speech','song','msp']):
    mid,z=out['transfer'][k];yy=3.58-1.1*i
    node(0,yy,['Speech (4)','Song (7)','MSP-Face (16)'][i],'west')
    node(16.22,yy,num(mid),'east','ink')
    used=[]
    for v0 in sorted(z):
        xp=X(v0)
        for k0 in [0,1,-1,2,-2,3,-3,4,-4]:
            yp=yy+k0*.158
            if all((xx-xp)**2+(yt-yp)**2>.160**2 for xx,yt in used):break
        used.append((xp,yp))
        dot(xp,yp,'graphite',2,.062)
    line(X(mid),yy-.29,X(mid),yy+.29,'teal,line width=1.85pt')
legend(4.33,4.42,'One speaker','graphite',2)
line(8.02,4.29,8.02,4.55,'teal,line width=1.85pt')
node(8.21,4.42,'All clips pooled','west','teal');node(16.22,4.42,'Pooled','east')
end('transfer')
# Categorical results across panels
start()
out['viewer']=panel
X=lambda z:4.1+10.1*(z+.02)/.04
for z0 in [-.02,-.01,0,.01,.02]:
    line(X(z0),.73,X(z0),4.79,'ink!68,line width=.70pt' if z0==0 else 'ink!42')
    node(X(z0),.45,('$%.2f$'%z0 if z0 else '0'))
node(9.15,.02,'Conditional CE difference (nats), paired minus mean')
for i,k in enumerate(['same','other','full']):
    yy=4.16-1.34*i
    node(0,yy,['Same panel','Opposite panel','Full training panel'][i],'west')
    for j0,t in enumerate(['observed','equal']):
        yp=yy+.203*(-1)**j0;c=['teal','rust'][j0]
        d=panel[t][k]
        line(X(d['ci'][0]),yp,X(d['ci'][1]),yp,c+',line width=.95pt')
        dot(X(d['delta']),yp,c,j0,.075)
        node(16.3,yp,num(d['delta']),'east',c)
node(16.3,5.03,'Difference','east','graphite');node(0,5.03,'Training votes','west','graphite');legend(4.18,5.03,'Observed vote counts','teal',0);legend(9.86,5.03,'Equalized vote counts','rust',1)
end('viewers')
# Matched human responses
start()
out['human']=m
X=lambda z:3.21+12.3*z/.25
for v in np.arange(0,.251,.05):
    line(X(v),.68,X(v),5.56,'ink!42')
    node(X(v),.39,'%.2f'%v)
node(0,6.00,'Corpus','west','graphite')
for i,k in enumerate(['CREMA','Speech','Song']):
    yy=4.85-1.70*i;node(0,yy,['CREMA-D','Speech','Song'][i],'west')
    node(0,yy-.40,('%s clips'%format(m[k]['matched'],',')),'west','graphite')
    for b,c in enumerate(['graphite','rust','teal']):
        lab=['Audio only','Video only','Mean of both'][b]
        if not i:legend(3.25+b*4.0,6.00,lab,c,b)
        yp=yy+.402*(1-b);d0=m[k]['gain'][b]
        line(X(0),yp,X(d0),yp,c+'!70,line width=.82pt');dot(X(d0),yp,c,b,.073)
        node(X(d0)+.20,yp,'%.3f'%d0,'west',c,'fill=white,inner sep=1pt')
node(9.43,-.05,'Conditional CE reduction for the correct clip (nats)')
end('human')
# Crossed seeds
start()
raw=np.asarray([[z[2] for z in r['crossed'] if z[0]==u0] for u0 in [13,37,71]])
mean=np.asarray([[z[3] for z in r['crossed'] if z[0]==u0][0] for u0 in [13,37,71]])
sv=np.asarray([z[1] for z in r['sls_by_seed']])
m2=np.column_stack([raw,mean,sv])
out['seed_contrasts']=m2.tolist()
node(0,3.51,'Model seed','west','ink',r'font=\sffamily\small\bfseries')
node(6.10,3.53,'Soft training vs. shuffled');node(13.37,3.53,'Paired vs. mean')
line(2,3.20,10.34,3.20);line(10.74,3.2,16.18,3.2)
for k,title in enumerate(['Shuffle 101','Shuffle 202','Shuffle 303','Soft','Sampled']):
    x0=3.40+2.81*k+(.31 if k>=3 else 0)
    node(x0,2.86,title)
    for b in range(3):
        yy=2.21-.76*b;v=m2[b,k];c='teal' if v<0 else 'rust'
        if k==0:node(0,yy,str([13,37,71][b]),'west')
        rect(x0-1.38,yy-.353,x0+1.38,yy+.353,c+'!'+str(min(100,int(abs(v)*4400))))
        node(x0,yy,'$%+.5f$'%v,color='white' if abs(v)>.015 else 'black')
end('seeds')
# Actor-conditional differences. The observed leader is removed in both predictions.
keep=u&(alt>0)
def score(z):
    z=z[keep].copy()
    q=y[keep].astype(float)
    for v0 in [z,q]:
        v0[np.arange(len(q)),w[keep]]=0
        v0/=v0.sum(1)[:,None]
    return -(q*np.log(np.clip(z,1e-15,1))).sum(1)
dc=score(p)-score(s)
dy=(y[keep].argsort(axis=1)[:,-1])
dh=(p[keep].argmax(1)==dy)*1.-(s[keep].argmax(1)==dy)
actors1=actors[keep]
ass=np.array([(dc[actors1==i].mean(),(actors1==i).sum(),dh[actors1==i].mean()) for i in np.unique(actors1)])
ass=ass[ass[:,0].argsort()]
assert len(ass)==77 and (ass[:,0]<0).sum()==63 and abs(dc.mean()+.032959926429)<.000001
out['actor_differences']=ass[:,:2].tolist()
start()
Y=lambda v:.78+(v+.09)*3.77/.13
X=lambda k:1.79+(k-.5)*14.42/77
for v0 in [-.08,-.06,-.04,-.02,0,.02,.04]:
    yp=Y(v0)
    node(1.40,yp,'$%+.2f$'%v0 if v0 else '0','east','graphite')
    line(1.73,yp,16.26,yp,'ink!73,line width=.68pt' if v0==0 else 'ink!42,line width=.55pt')
for k,(dc0,cnt) in enumerate(ass[:,:2],1):
    xp=X(k)
    rect(xp-.074,Y(0),xp+.074,Y(dc0),'teal' if dc0<0 else 'rust')
for k in [1,10,20,30,40,50,60,70,77]:node(X(k),.52,str(k))
node(9.0,.055,'Held-out actors ordered by conditional CE difference')
node(.19,2.72,'Difference (nats)','center','ink','rotate=90')
legend(2.60,4.98,'Lower loss with paired votes (63 actors)','teal',1)
legend(10.18,4.98,'Lower loss with shuffled votes (14)','rust',1)
end('actors')
(here/'figure_source_data.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')

# Build two full-width figures in manuscript units. Retain 8 pt text at final size.
def paired_panels(base_dir):
    from pathlib import Path
    import json,csv
    base_dir=Path(base_dir)
    src=base_dir.parent/'paper/source'
    rows=list(csv.DictReader((base_dir.parent/'results/intervals.csv').open(encoding='utf-8-sig')))
    data=json.loads((base_dir/'figure_source_data.json').read_text(encoding='utf8'))
    D=data['actor_differences']
    assert len(D)==77 and sum(d<0 for d,n in D)==63 and sum(n for d,n in D)==5006
    for fig in [2,4]:
        records=[r for r in rows if int(r['figure'])==fig]
        t=[r'\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,inner sep=0pt,line width=.55pt]']
        def lab(x,y,z,anchor='center',col='ink',bold=False):
            t.append(r'\node[anchor=%s,text=%s%s] at (%.4f,%.4f) {%s};'%(anchor,col,r',font=\sffamily\footnotesize\bfseries' if bold else '',x,y,z))
        def line(x,y,x1,y1,col='ink!40',width=.55):
            t.append(r'\draw[%s,line width=%.2fpt] (%.5f,%.5f)--(%.5f,%.5f);'%(col,width,x,y,x1,y1))
        def rect(x,y,x1,y1,col):
            t.append(r'\fill[%s] (%.5f,%.5f) rectangle (%.5f,%.5f);'%(col,x,y,x1,y1))
        def dot(x,y,col,box=False):
            if not box:t.append(r'\fill[%s] (%.5f,%.5f) circle (2pt);'%(col,x,y))
            else:rect(x-.063,y-.063,x+.063,y+.063,col)
        def tick(v):return '$%.2f$'%v if abs(v)>1e-8 else '0'
        def val(v):return '$%+.4f$'%v
        header=4.86
        lab(0,header,r'A\quad Group' if fig==2 else r'A\quad Model','west',bold=True)
        if fig==2:lab(2.55,header,'Clips','east',bold=True)
        lab(8.03,header,'Difference','east',bold=True)
        line(0,4.61,8.03,4.61,'ink!65')
        line(8.32,.01,8.32,4.96,'ink!40')
        if fig==2:
            lo,hi=-.062,.010
            ticks=[-.06,-.04,-.02,0]
            yy=[4.32,3.79,3.34,2.89,2.44,1.91,1.46,1.01]
            line(0,4.06,8.03,4.06)
            line(0,2.17,8.03,2.17)
        else:
            lo,hi=-.042,.034
            ticks=[-.04,-.02,0,.02]
            yy=[3.95,3.53,2.64,2.22,1.80,1.38,.96]
            lab(0,4.36,r'vs.\ Shuffled','west',bold=True)
            lab(0,3.07,r'vs.\ Mean','west',bold=True)
            line(0,3.29,8.03,3.29)
        x=lambda a:2.93+3.71*(a-lo)/(hi-lo)
        for v in ticks:
            line(x(v),.72,x(v),4.61,'ink!75' if not v else 'ink!42',.73 if not v else .55)
            lab(x(v),.45,tick(v))
        for i,(r,y) in enumerate(zip(records,yy)):
            col=('ink' if i==0 else 'teal' if i<5 else 'rust') if fig==2 else ('teal' if i<2 else 'rust')
            lab(0,y,r['label'],'west')
            if fig==2:lab(2.55,y,format(int(r['n']),','),'east')
            a,b,c=[float(r[z]) for z in ('lower_95','paired_minus_control_nats','upper_95')]
            assert lo<a<=b<=c<hi
            line(x(a),y,x(c),y,col,1.00)
            dot(x(b),y,col,col=='rust')
            lab(8.03,y,val(b),'east')
        lab(4.35,.026,'Conditional CE difference (nats)')
        if fig==2:
            lab(8.62,header,r'B\quad Actors','west',bold=True)
            for xp,txt,cl in [(10.68,'Paired lower (63)','teal'),(13.73,'Shuffled lower (14)','rust')]:
                rect(xp-.07,header-.07,xp+.07,header+.07,cl)
                lab(xp+.16,header,txt,'west',cl)
            y=lambda a:.72+(a+.09)*3.65/.13
            x=lambda k:10.04+(k-.5)*6.46/77
            for v in [-.08,-.06,-.04,-.02,0,.02,.04]:
                line(10.04,y(v),16.5,y(v),'ink!70' if not v else 'ink!40',.75 if not v else .55)
                lab(9.90,y(v),tick(v),'east')
            for k,(v,n) in enumerate(D,1):
                rect(x(k)-.032,y(0),x(k)+.032,y(v),'teal' if v<0 else 'rust')
            for k in [1,10,20,30,40,50,60,70,77]:lab(x(k),.45,str(k))
            t.append(r'\node[rotate=90] at (8.795,2.55) {Difference (nats)};')
            lab(13.27,.026,'Actors ordered by loss difference')
        else:
            lab(8.62,header,r'B\quad Training panel','west',bold=True)
            lab(16.53,header,'Difference','east',bold=True)
            line(8.62,4.61,16.53,4.61,'ink!65')
            for xp,txt,cl in [(8.82,'Observed counts','teal'),(12.48,'Equalized counts','rust')]:
                dot(xp,4.31,cl,cl=='rust')
                lab(xp+.18,4.31,txt,'west',cl)
            x=lambda v:11.07+3.96*(v+.021)/.042
            for v in [-.02,-.01,0,.01,.02]:
                line(x(v),.72,x(v),4.01,'ink!75' if not v else 'ink!42',.75 if not v else .55)
                lab(x(v),.45,tick(v))
            for i,(grp,group) in enumerate([('same','Same'),('other','Opposite'),('full','Both')]):
                yp=3.46-i*1.10
                lab(8.64,yp,group,'west')
                for a,key in enumerate(['observed','equal']):
                    c=['teal','rust'][a];d=data['viewer'][key][grp]
                    y=yp+(.21 if not a else -.21)
                    assert -.021<d['ci'][0]<=d['delta']<=d['ci'][1]<.021
                    line(x(d['ci'][0]),y,x(d['ci'][1]),y,c,1)
                    dot(x(d['delta']),y,c,bool(a))
                    lab(16.53,y,val(d['delta']),'east',c)
            lab(12.85,.026,'Conditional CE difference (nats)')
        t.append(r'\end{tikzpicture}')
        (src/'plots'/('fold_actor.tex' if fig==2 else 'control_viewer.tex')).write_text('\n'.join(t)+'\n',encoding='utf8')
paired_panels(Path(__file__).resolve().parent)
