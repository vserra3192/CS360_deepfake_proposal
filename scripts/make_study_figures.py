"""Render aggregate full-study figures; requires matplotlib (separate from inference)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('docs/figures')
DATA = json.loads((OUT/'source-summary.json').read_text())
ROWS = {(r['detector'],r['condition']):r for r in DATA}
CONDITIONS = ['baseline','jpeg_95','jpeg_75','jpeg_50','jpeg_25','resize_75','resize_50','resize_25']
LABELS = ['Baseline','JPEG quality 95','JPEG quality 75','JPEG quality 50','JPEG quality 25','Resize to 75%','Resize to 50%','Resize to 25%']
MODELS = [('xception','Xception','#0072B2'),('efficientnetb4','EfficientNet-B4','#D55E00')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#243447','text.color':'#243447','pdf.fonttype':42})

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=190,facecolor='white')
    fig.savefig(OUT/f'{name}.pdf',facecolor='white')
    plt.close(fig)

def footer(fig, text):
    fig.text(.02,.025,text,fontsize=9,color='#526171',va='bottom')

fig,ax=plt.subplots(figsize=(11,6.7))
fig.subplots_adjust(left=.20,right=.97,top=.81,bottom=.16)
y=np.arange(8)
for j,(model,label,color) in enumerate(MODELS):
    values=np.array([ROWS[model,c]['auc'] for c in CONDITIONS])
    lows=np.array([ROWS[model,c]['auc_ci_low'] for c in CONDITIONS]);highs=np.array([ROWS[model,c]['auc_ci_high'] for c in CONDITIONS])
    ax.errorbar(values,y+(-.13 if j==0 else .13),xerr=[values-lows,highs-values],fmt='o' if j==0 else 's',color=color,label=label,capsize=3,markersize=6,lw=1.5)
ax.set(yticks=y,yticklabels=LABELS,xlim=(.84,1.003),xlabel='Video AUC — higher is better (zoomed axis; full range 0–1)')
ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Detector ranking performance across edits',x=.02,ha='left',fontsize=19,y=.97)
fig.text(.02,.91,'192 evaluation videos • 96 real / 96 fake • 10 crops averaged per video',fontsize=11)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False)
footer(fig,'Bars: 95% percentile intervals from 1,000 source-group bootstrap draws (48 groups).\nEdits apply to aligned 256px face crops from c23 videos; resize % refers to each image dimension.')
save(fig,'01_auc')

fig,axes=plt.subplots(1,2,figsize=(13,6.8),sharey=True)
fig.subplots_adjust(left=.15,right=.96,top=.77,bottom=.17,wspace=.17)
for ax,metric,title in zip(axes,['missed_fake_rate','false_positive_rate'],['Fake videos missed','Real videos incorrectly flagged']):
    for j,(model,label,color) in enumerate(MODELS):
        vals=[round(96*ROWS[model,c][metric]) for c in CONDITIONS]
        bars=ax.barh(y+(-.18 if j==0 else .18),vals,height=.33,label=label,color=color)
        ax.bar_label(bars,padding=4,fontsize=10)
    ax.set(xlim=(0,48),xticks=[0,12,24,36,48],xlabel='Number of videos (out of 96)',title=title)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
axes[0].set(yticks=y,yticklabels=LABELS);axes[0].invert_yaxis()
fig.suptitle('Errors at the frozen decision thresholds',x=.02,ha='left',fontsize=19,y=.97)
fig.text(.02,.91,'Counts show both sides of the tradeoff: missed fakes and false alarms.',fontsize=11)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.15,.88),ncol=2,frameon=False)
footer(fig,'Video thresholds: Xception 0.741432 • EfficientNet-B4 0.900423. Score ≥ threshold means fake.\nDescriptive counts; uncertainty intervals are available in source-summary.json. No inference failures or further exclusions.')
save(fig,'02_error_counts')

result_headers=['Condition','Xception\nAUC','Xception\nmissed / 96','Xception\nfalse alarms / 96','B4\nAUC','B4\nmissed / 96','B4\nfalse alarms / 96']
result_rows=[]
for c,label in zip(CONDITIONS,LABELS):
    a,b=ROWS['xception',c],ROWS['efficientnetb4',c]
    result_rows.append([label,f"{a['auc']:.4f}",str(round(96*a['missed_fake_rate'])),str(round(96*a['false_positive_rate'])),f"{b['auc']:.4f}",str(round(96*b['missed_fake_rate'])),str(round(96*b['false_positive_rate']))])
cohort_headers=['Stage / split','Videos','Real','Deepfakes','Face2Face','Frame slots']
cohort_rows=[['Original selection','240','120','60','60','2,400'],['Alignment exclusions','6','2','4','0','60'],['Visual-review exclusions','4','2','1','1','40'],['Final calibration','38','20','8','10','380'],['Final evaluation','192','96','47','49','1,920']]

def table_figure(headers,rows,title,subtitle,notes,name,width):
    fig,ax=plt.subplots(figsize=(width,5.8));fig.subplots_adjust(left=.02,right=.98,top=.78,bottom=.17);ax.axis('off')
    widths=([.22,.10,.13,.17,.10,.13,.15] if len(headers)==7 else [.32,.12,.12,.15,.15,.14])
    table=ax.table(cellText=rows,colLabels=headers,colWidths=widths,cellLoc='center',bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(10.5)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('white');cell.set_linewidth(2)
        if r==0:cell.set_facecolor('#243447');cell.get_text().set_color('white');cell.get_text().set_weight('bold')
        else:cell.set_facecolor('#EDF2F6' if r%2 else '#F8FAFC')
        if c==0:cell.get_text().set_ha('left')
    fig.suptitle(title,x=.02,ha='left',fontsize=19,y=.96)
    fig.text(.02,.87,subtitle,fontsize=11)
    footer(fig,notes);save(fig,name)

table_figure(result_headers,result_rows,'Full-study results at a glance','Video-level results • Same 192 evaluation videos in every condition','Missed: fake videos classified as real. False alarms: real videos classified as fake.\nAUC measures ranking; error counts use fixed, separately calibrated thresholds. B4 = EfficientNet-B4.','03_results_table',14)
table_figure(cohort_headers,cohort_rows,'How the final cohort was formed','Ten sampled frame slots per video • No replacement videos were selected','Exclusions are subtracted from the original selection; final calibration and evaluation are the retained splits.\nCalibration: 10 source groups. Evaluation: 48 source groups. No additional exclusions during inference.','04_cohort_table',11)

def md_table(headers,rows):
    return '| '+' | '.join(h.replace('\n',' ') for h in headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(r)+' |\n' for r in rows)
(OUT/'tables.md').write_text('# Full-study tables\n\n## Video-level results\n\n'+md_table(result_headers,result_rows)+'\nMissed fakes and false alarms each have denominator 96. AUC is rounded to four decimals.\n\n## Cohort and attrition\n\n'+md_table(cohort_headers,cohort_rows)+'\nAll exclusions occurred before evaluation scoring. Final retained total: 230 videos / 2,300 crops.\n')
print('Created four PNG/PDF pairs and editable Markdown tables.')
