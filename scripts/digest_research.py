import json, glob, os

os.chdir('/home/z/my-project/research')
for f in sorted(glob.glob('*.json')):
    print('=' * 20, f)
    try:
        data = json.load(open(f))
        items = data if isinstance(data, list) else data.get('results', [])
        for it in items[:6]:
            name = (it.get('name') or '')[:110]
            host = it.get('host_name') or ''
            date = it.get('date') or ''
            sn = (it.get('snippet') or '').replace('\n', ' ')[:230]
            print(f'- [{host} {date}] {name}\n  {sn}')
    except Exception as e:
        print('ERR', e)
