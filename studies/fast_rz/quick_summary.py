from pathlib import Path
import csv, sys
root=Path("output/fast_rz/diagnostics")
def read(file):
    with file.open() as f:return next(csv.DictReader(f))
rows={p.name.split('_summary')[0]:read(p) for p in root.glob('*_summary.csv')}
mapping = {'cpu5_mass128':'rotating','cpu5_mix128':'mix0625','end1_mix128':'mix0625','end5_mix128':'mix0625','end5_mass256':'mass_six','end5_mix256':'heat_only','jaxend5_mix128':'mix0625'}
fields=('sink','r2_budget','mean_jstar','R50','losses','cold_z_rms','h_hot','cold_vz2_over_T')
print('Name',*fields)
for run in sys.argv[1:] or mapping:
    if run not in rows:continue
    ref=rows[mapping[run]]
    print(run,*[round(float(rows[run][k]),6) for k in fields])
    print('% change',*[round(100*(float(rows[run][k])/float(ref[k])-1),3) for k in fields])
for tag,ref in [('mass','rotating'),('mix','mix0625')]:
    file=root/f'start1_{tag}128_launch.csv'
    if file.is_file() and 'cpu5_'+tag+'128' in rows:
        a,b,c=[float(x) for x in (rows[ref]['E8'],read(file)['energy_plus'],rows['cpu5_'+tag+'128']['E8'])]
        print(tag,'outgoing',round(a,6),round(b,6),round(c,6),'two relative to global and reference (%)',round(100*(c/b-1),4),round(100*(c/a-1),4))
