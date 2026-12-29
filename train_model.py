"""Beginner-friendly, dependency-free logistic regression demo for IBM HR data.
Run: python src/train_model.py
The fixed seed makes the stratified 80/20 split reproducible.
"""
import csv, json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data' / 'WA_Fn-UseC_-HR-Employee-Attrition.csv'
OUT = ROOT / 'results'
FIG = ROOT / 'figures'
NUMERIC = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'YearsInCurrentRole']
CATEGORICAL = ['OverTime', 'BusinessTravel', 'Department', 'JobRole', 'MaritalStatus']
TARGET = 'Attrition'
SEED, TEST_FRACTION = 42, 0.20

def sigmoid(z):
    if z >= 0: return 1.0 / (1.0 + math.exp(-min(z, 35)))
    ez = math.exp(max(z, -35)); return ez / (1.0 + ez)

def auc_rank(y, scores):
    pairs = sorted(zip(scores, y)); n1 = sum(y); n0 = len(y) - n1
    rank_sum = 0.0; i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]: j += 1
        avg_rank = ((i + 1) + j) / 2
        rank_sum += avg_rank * sum(label for _, label in pairs[i:j]); i = j
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float('nan')

def main():
    with INPUT.open(newline='', encoding='utf-8-sig') as f: rows = list(csv.DictReader(f))
    assert rows and all(c in rows[0] for c in NUMERIC + CATEGORICAL + [TARGET])
    y_all = [1 if r[TARGET].strip() == 'Yes' else 0 for r in rows]
    yes = [i for i, y in enumerate(y_all) if y == 1]; no = [i for i, y in enumerate(y_all) if y == 0]
    rng = random.Random(SEED); rng.shuffle(yes); rng.shuffle(no)
    ntest_yes = round(len(yes) * TEST_FRACTION); ntest_no = round(len(no) * TEST_FRACTION)
    test_idx = sorted(yes[:ntest_yes] + no[:ntest_no]); test_set = set(test_idx)
    train_idx = [i for i in range(len(rows)) if i not in test_set]
    means, scales = {}, {}
    for c in NUMERIC:
        vals = [float(rows[i][c]) for i in train_idx]; means[c] = sum(vals)/len(vals)
        sd = math.sqrt(sum((v-means[c])**2 for v in vals)/len(vals)); scales[c] = sd or 1.0
    categories = {c: sorted({r[c].strip() for r in rows}) for c in CATEGORICAL}
    feature_names = NUMERIC + [f'{c}={v}' for c in CATEGORICAL for v in categories[c][1:]]
    def encode(r):
        x = [(float(r[c])-means[c])/scales[c] for c in NUMERIC]
        for c in CATEGORICAL:
            x.extend([1.0 if r[c].strip()==v else 0.0 for v in categories[c][1:]])
        return x
    X = [encode(r) for r in rows]; p = len(feature_names); w = [0.0]*(p+1)
    # Batch gradient descent on binary cross-entropy with small L2 penalty.
    lr, reg, epochs = 0.08, 0.02, 1000
    for epoch in range(epochs):
        grad = [0.0]*(p+1)
        for i in train_idx:
            x = X[i]; pred = sigmoid(w[0] + sum(a*b for a,b in zip(w[1:],x)))
            err = pred-y_all[i]; grad[0] += err
            for j, val in enumerate(x, 1): grad[j] += err*val
        n = len(train_idx)
        w[0] -= lr*grad[0]/n
        for j in range(1,p+1): w[j] -= lr*(grad[j]/n + reg*w[j])
    scores = [sigmoid(w[0]+sum(a*b for a,b in zip(w[1:],X[i]))) for i in test_idx]
    yt = [y_all[i] for i in test_idx]; yp = [1 if s >= 0.5 else 0 for s in scores]
    tp=sum(a==1 and b==1 for a,b in zip(yt,yp)); tn=sum(a==0 and b==0 for a,b in zip(yt,yp))
    fp=sum(a==0 and b==1 for a,b in zip(yt,yp)); fn=sum(a==1 and b==0 for a,b in zip(yt,yp))
    precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
    specificity=tn/(tn+fp) if tn+fp else 0; f1=2*precision*recall/(precision+recall) if precision+recall else 0
    metrics={'n_total':len(rows),'n_train':len(train_idx),'n_test':len(test_idx),'train_attrition_rate':sum(y_all[i] for i in train_idx)/len(train_idx),'test_attrition_rate':sum(yt)/len(yt),'seed':SEED,'test_fraction':TEST_FRACTION,'threshold':0.5,'accuracy':(tp+tn)/len(yt),'precision':precision,'recall':recall,'specificity':specificity,'f1':f1,'roc_auc':auc_rank(yt,scores),'tn':tn,'fp':fp,'fn':fn,'tp':tp,'model':'L2-regularized binary logistic regression','features':feature_names,'numeric_means_train':means,'numeric_sd_train':scales,'categories':categories,'intercept':w[0],'coefficients':dict(zip(feature_names,w[1:])),'epochs':epochs,'learning_rate':lr,'l2_penalty':reg}
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    (OUT/'metrics_and_model.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    with (OUT/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        cw=csv.writer(f); cw.writerow(['source_row_number','actual_attrition','predicted_probability','predicted_class_at_0_5'])
        for i,s,pred in zip(test_idx,scores,yp): cw.writerow([i+2,y_all[i],f'{s:.8f}',pred])
    # Lightweight SVG figures, viewable in a browser and suitable for repository use.
    svg_confusion(FIG/'confusion_matrix.svg',tn,fp,fn,tp)
    svg_roc(FIG/'roc_curve.svg',yt,scores)
    with (OUT/'evaluation_summary.csv').open('w',newline='',encoding='utf-8') as f:
        cw=csv.writer(f); cw.writerow(['Metric','Value']);
        for k in ['n_total','n_train','n_test','train_attrition_rate','test_attrition_rate','accuracy','precision','recall','specificity','f1','roc_auc','tn','fp','fn','tp']: cw.writerow([k,metrics[k]])
    print(json.dumps({k:metrics[k] for k in ['n_train','n_test','test_attrition_rate','accuracy','precision','recall','specificity','f1','roc_auc','tn','fp','fn','tp']},indent=2))

def svg_confusion(path,tn,fp,fn,tp):
    cells=[('True negative',tn,60,100),('False positive',fp,290,100),('False negative',fn,60,260),('True positive',tp,290,260)]
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="480" viewBox="0 0 760 480"><rect width="100%" height="100%" fill="#fff"/><text x="380" y="42" text-anchor="middle" font-family="Arial" font-size="24" font-weight="bold">Confusion matrix at threshold 0.50</text><text x="380" y="75" text-anchor="middle" font-family="Arial" font-size="15">Rows: actual outcome | Columns: predicted outcome</text>']
    for label,val,x,y in cells:
        s += [f'<rect x="{x}" y="{y}" width="190" height="120" rx="12" fill="#e9f1f8" stroke="#496b8a" stroke-width="2"/>',f'<text x="{x+95}" y="{y+48}" text-anchor="middle" font-family="Arial" font-size="18">{label}</text>',f'<text x="{x+95}" y="{y+88}" text-anchor="middle" font-family="Arial" font-size="30" font-weight="bold">{val}</text>']
    s += ['<text x="380" y="450" text-anchor="middle" font-family="Arial" font-size="14">Predicted: stayed (0)  ← left | right →  left (1)</text></svg>']
    path.write_text(''.join(s),encoding='utf-8')

def svg_roc(path,y,scores):
    pts=[]
    for threshold in [1.01]+[i/100 for i in range(100,-1,-1)]+[-0.01]:
        pred=[s>=threshold for s in scores]; pos=sum(y); neg=len(y)-pos
        tpr=sum(p and a for p,a in zip(pred,y))/pos if pos else 0
        fpr=sum(p and not a for p,a in zip(pred,y))/neg if neg else 0
        pts.append((fpr,tpr))
    coords=' '.join(f'{80+x*600:.1f},{400-v*320:.1f}' for x,v in pts)
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="480"><rect width="100%" height="100%" fill="white"/><text x="380" y="36" text-anchor="middle" font-family="Arial" font-size="23" font-weight="bold">ROC curve for held-out test data</text><line x1="80" y1="400" x2="680" y2="80" stroke="#999" stroke-dasharray="8 6"/><polyline points="{coords}" fill="none" stroke="#146c94" stroke-width="4"/><line x1="80" y1="400" x2="680" y2="400" stroke="#333"/><line x1="80" y1="400" x2="80" y2="80" stroke="#333"/><text x="380" y="455" text-anchor="middle" font-family="Arial" font-size="16">False positive rate</text><text x="22" y="240" transform="rotate(-90 22 240)" text-anchor="middle" font-family="Arial" font-size="16">True positive rate</text><text x="80" y="425" font-family="Arial" font-size="13">0</text><text x="650" y="425" font-family="Arial" font-size="13">1</text><text x="60" y="85" font-family="Arial" font-size="13">1</text></svg>',encoding='utf-8')

if __name__=='__main__': main()
