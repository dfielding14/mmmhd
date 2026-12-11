from flow_phase_budget import replay
from flow_waves import write_table
from pathlib import Path
import sys
base=Path('output/fast_rz')
for arg in sys.argv[1:]:
    name,block=arg.split(':')
    folder = next((base/name).glob('n*/rs0.1'))
    row = replay(folder,int(block))
    write_table(base/'diagnostics'/f'{name}_phase_{block}.csv',[row])
    print(name,block,'exact replay',row['matched'],'phase',row['phase_error'],'budget',row['budget_error'],
          'steps',row['steps'],'radiated',row['radiated'],flush=True)
