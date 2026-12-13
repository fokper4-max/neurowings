"""Локальная история пасеки. Открытие записей не меняет файлы сканов."""
from __future__ import annotations

import sqlite3
from pathlib import Path
import json
import math
import stat
from datetime import datetime


_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS apiaries(
 id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
 region TEXT DEFAULT '', notes TEXT DEFAULT '', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS colonies(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 apiary_id INTEGER REFERENCES apiaries(id) ON DELETE SET NULL, name TEXT NOT NULL,
 queen_number TEXT DEFAULT '', queen_year INTEGER, opalith_color TEXT DEFAULT '',
 scutum_width_mm REAL, tergite_color TEXT DEFAULT '',
 mother_colony_id INTEGER REFERENCES colonies(id) ON DELETE SET NULL,
 father_line TEXT DEFAULT '', mating_type TEXT DEFAULT 'free_mated',
 generation_num INTEGER DEFAULT 1, comb_age TEXT DEFAULT '', status TEXT DEFAULT 'active',
 notes TEXT DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS morphometry_records(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 colony_id INTEGER NOT NULL REFERENCES colonies(id) ON DELETE CASCADE,
 measured_year INTEGER NOT NULL, measured_date TEXT NOT NULL,
 caste TEXT DEFAULT 'worker', landmark_mode INTEGER DEFAULT 8, sample_size INTEGER DEFAULT 0,
 eval_breed TEXT DEFAULT '', total_score INTEGER DEFAULT 0, max_score INTEGER DEFAULT 18,
 breed_match_pct REAL DEFAULT 0.0, ci_mean REAL DEFAULT 0.0, ci_std REAL DEFAULT 0.0,
 dsa_mean REAL DEFAULT 0.0, dsa_std REAL DEFAULT 0.0, hi_mean REAL DEFAULT 0.0,
 hi_std REAL DEFAULT 0.0, hamuli_mean REAL, extra_venation_pct REAL,
 passport_id TEXT DEFAULT '', source_path TEXT DEFAULT '', payload_json TEXT DEFAULT '{}',
 created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bonitation_records(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 colony_id INTEGER NOT NULL REFERENCES colonies(id) ON DELETE CASCADE,
 season_year INTEGER NOT NULL, honey_kg REAL, apiary_avg_honey_kg REAL,
 wintering_score INTEGER, spring_dev_score INTEGER, egg_laying_score INTEGER,
 non_swarming_score INTEGER, gentleness_score INTEGER, breed_score_5 INTEGER,
 varroa_wash_pct REAL, pin_test_6h_pct REAL, vsh_smr_pct REAL, recapping_inf_pct REAL,
 brood_spotted_pct REAL, notes TEXT DEFAULT '', created_at TEXT NOT NULL);
"""


def _now():
    return datetime.now().isoformat(timespec='seconds')


def _number(value, low=0, high=None):
    value = float(value)
    if not math.isfinite(value) or value < low or (high is not None and value > high):
        raise ValueError('Число вне допустимого диапазона')
    return value


def compute_bonitation_360(bonitation: dict, morpho_record: dict | None = None) -> dict:
    """Рабочие шкалы 35/100. Неполные записи не получают племенной класс.

    Мёд: 1..5 за <60%, <80%, <100%, <120%, >=120% среднего.
    Борнус: 12 * балл породы / 5, 24 * сумма трёх признаков / 15,
    64 * отношение мёда к среднему (потолок 64). Это явная рабочая
    нормировка: без таблицы первоисточника историческая точность не заявляется.
    """
    b, m = dict(bonitation), dict(morpho_record or {})
    for key, value in b.items():
        if value is not None and (key.endswith('_score') or key == 'breed_score_5'):
            if _number(value, 1, 5) != int(value):
                raise ValueError('Баллы должны быть целыми от 1 до 5')
        if value is not None and key.endswith('_pct'):
            _number(value, 0, 100)
    ratio = None
    if b.get('honey_kg') is not None:
        _number(b['honey_kg'])
    if b.get('apiary_avg_honey_kg') is not None:
        _number(b['apiary_avg_honey_kg'])
    if b.get('honey_kg') is not None and b.get('apiary_avg_honey_kg', 0):
        ratio = b['honey_kg'] / b['apiary_avg_honey_kg']
    honey_score = None if ratio is None else 1 + sum(ratio >= x for x in (.6, .8, 1., 1.2))
    breed = b.get('breed_score_5')
    if breed is None and m.get('total_score') is not None:
        # Именно шкала 0..18, независимо от других режимов морфометрии.
        clamped = max(0.0, min(18.0, _number(m['total_score'], -100, 18)))
        breed = int(math.floor(1 + clamped * 4 / 18 + .5))
    scores = {k: b.get(k) for k in ('wintering_score', 'spring_dev_score',
              'egg_laying_score', 'non_swarming_score', 'gentleness_score')}
    scores.update(honey_score_5=honey_score, breed_score_5=breed)
    missing = [k for k, v in scores.items() if v is None]
    total = None if missing else sum(scores.values())
    label = 'Недостаточно данных' if total is None else (
        'Выбраковка' if total < 12 else 'Пользовательная / контроль' if total <= 24
        else 'Племенная (элита)' if total <= 30 else 'Суперэлита')
    biology_keys = ('spring_dev_score', 'gentleness_score', 'non_swarming_score')
    morphology = None if breed is None else 12 * breed / 5
    biology = (None if any(b.get(k) is None for k in biology_keys)
               else 24 * sum(b[k] for k in biology_keys) / 15)
    productivity = None if ratio is None else 64 * min(ratio, 1)
    bornus = (None if None in (morphology, biology, productivity)
              else round(morphology + biology + productivity, 2))
    resistance = {}
    for key, threshold, strict in (('varroa_wash_pct', 3, False),
                                   ('pin_test_6h_pct', 90, True), ('vsh_smr_pct', 75, True)):
        value = b.get(key)
        resistance[key] = None if value is None else (value > threshold if strict else value <= threshold)
    vsh = b.get('vsh_smr_pct')
    vsh_label = ('Нет данных' if vsh is None else 'Для племени' if vsh > 75
                 else 'Хорошо' if 40 <= vsh <= 60 else 'Нужна дополнительная оценка')
    one_sided = m.get('total_score', 0) >= 15 and (
        (b.get('wintering_score') is not None and b['wintering_score'] <= 2) or
        (b.get('gentleness_score') is not None and b['gentleness_score'] <= 2) or
        (ratio is not None and ratio < .8))
    alerts = []
    if one_sided:
        alerts.append('Крылья отличные, но хозяйственные качества проседают - не выводите маток вслепую только по крыльям!')
    return dict(malkov_score=total, malkov_class=label, scores=scores, missing_fields=missing,
                bornus_score=bornus, bornus_components=dict(morphology=morphology,
                biology=biology, productivity=productivity), honey_ratio=ratio,
                resistance=resistance, vsh_label=vsh_label, anti_one_sided=one_sided,
                alerts=alerts, normalization_ru='Рабочая нормировка шкал, формулы указаны в справке функции.')


class ApiaryDB:
    """Одна локальная база, явное закрытие или with ApiaryDB(...)."""

    def __init__(self, db_path: Path | None = None, *, read_only: bool = False):
        self.db_path = Path(db_path) if db_path is not None else Path.home() / '.neurowings_apiary.sqlite3'
        self.read_only = bool(read_only)
        self._connection = None
        self._closed = False
        self._read_stamp = None
        if self.read_only:
            self._reader_path = self.db_path.resolve()
            self._refresh_reader()
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.db_path), timeout=10)
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute('PRAGMA journal_mode=WAL')
            self._connection.execute('PRAGMA foreign_keys=ON')
            with self._connection:
                self._connection.executescript(_SCHEMA)
                self._connection.execute("INSERT OR IGNORE INTO schema_meta VALUES ('version', '1')")
        except Exception:
            self.close()
            raise

    def _reader_stamp(self):
        try:
            info = self._reader_path.stat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            return None
        if Path(str(self._reader_path) + '-wal').is_file():
            return ('wal', info.st_ino)
        return ('file', info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _refresh_reader(self):
        if self._closed:
            return
        stamp = self._reader_stamp()
        if stamp == self._read_stamp:
            return
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        self._read_stamp = None
        if stamp is None:
            return
        uri = self._reader_path.as_uri() + '?mode=ro'
        if stamp[0] == 'file':
            # Для закрытой WAL-базы SQLite иначе создаёт -wal и -shm при чтении.
            uri += '&immutable=1'
        reader = sqlite3.connect(uri, uri=True, timeout=10)
        reader.row_factory = sqlite3.Row
        reader.execute('PRAGMA query_only=ON')
        self._connection = reader
        self._read_stamp = stamp

    @property
    def connection(self):
        if self.read_only:
            self._refresh_reader()
        if self._connection is None:
            raise RuntimeError('База уже закрыта')
        return self._connection

    def close(self):
        self._closed = True
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self):
        if not self.read_only:
            self.connection
        return self

    def __exit__(self, *args):
        self.close()

    def _rows(self, sql, args=()):
        for _ in range(3):
            if self.read_only:
                self._refresh_reader()
            connection = self._connection if self.read_only else self.connection
            if connection is None:
                return []
            try:
                rows = [dict(row) for row in connection.execute(sql, args)]
            except sqlite3.DatabaseError as exc:
                if self.read_only and self._reader_stamp() != self._read_stamp:
                    continue
                if isinstance(exc, sqlite3.OperationalError) and 'no such table:' in str(exc):
                    return []
                raise
            # Если во время чтения появился писатель или обновился файл базы,
            # повторяем запрос с новым подключением. В режиме WAL снимок ведёт SQLite.
            if not self.read_only or self._read_stamp[0] == 'wal' or self._read_stamp == self._reader_stamp():
                return rows
        raise sqlite3.OperationalError('База пасеки меняется. Повторите чтение.')

    def _require_writable(self):
        if self.read_only:
            raise PermissionError('База пасеки открыта только для чтения на тарифе Free.')

    def _fields(self, table, values, excluded=()):
        allowed = {r['name'] for r in self.connection.execute(f'PRAGMA table_info({table})')}
        unknown = set(values) - (allowed - {'id', 'created_at'} - set(excluded))
        if unknown:
            raise ValueError('Неизвестные поля: ' + ', '.join(sorted(unknown)))
        return dict(values)

    def _insert(self, table, values):
        self._require_writable()
        columns = ','.join(values)
        marks = ','.join('?' for _ in values)
        with self.connection:
            return self.connection.execute(f'INSERT INTO {table} ({columns}) VALUES ({marks})',
                                           tuple(values.values())).lastrowid

    def ensure_apiary(self, name, region='', notes='') -> int:
        self._require_writable()
        name = str(name).strip()
        if not name:
            raise ValueError('Введите название пасеки')
        with self.connection:
            self.connection.execute('INSERT OR IGNORE INTO apiaries(name,region,notes,created_at) VALUES (?,?,?,?)',
                                    (name, region, notes, _now()))
        return self.connection.execute('SELECT id FROM apiaries WHERE name=?', (name,)).fetchone()[0]

    def upsert_colony(self, name=None, *, colony_id=None, **fields) -> int:
        self._require_writable()
        values = self._fields('colonies', fields, ('updated_at',))
        if name is not None:
            if not str(name).strip():
                raise ValueError('Введите название семьи')
            values['name'] = str(name).strip()
        if values.get('mating_type', 'free_mated') not in ('free_mated', 'island', 'iom_sdi', 'iom_mdi'):
            raise ValueError('Неизвестный тип спаривания')
        if values.get('generation_num') is not None:
            n = _number(values['generation_num'], 1, 1000)
            if n != int(n):
                raise ValueError('Поколение должно быть целым')
        if values.get('scutum_width_mm') is not None:
            _number(values['scutum_width_mm'], .01, 20)
        values['updated_at'] = _now()
        if colony_id is None:
            if 'name' not in values:
                raise ValueError('Введите название семьи')
            values['created_at'] = values['updated_at']
            return self._insert('colonies', values)
        if self.get_colony(colony_id) is None:
            raise ValueError('Семья не найдена')
        with self.connection:
            self.connection.execute('UPDATE colonies SET ' + ','.join(f'{k}=?' for k in values)
                                    + ' WHERE id=?', (*values.values(), colony_id))
        return colony_id

    def list_colonies(self, apiary_id=None) -> list[dict]:
        return self._rows('SELECT * FROM colonies' + ('' if apiary_id is None else ' WHERE apiary_id=?')
                          + ' ORDER BY name,id', () if apiary_id is None else (apiary_id,))

    def get_colony(self, colony_id: int) -> dict | None:
        rows = self._rows('SELECT * FROM colonies WHERE id=?', (colony_id,))
        return rows[0] if rows else None

    def add_morphometry_record(self, colony_id: int, measured_year=None, **fields) -> int:
        self._require_writable()
        values = self._fields('morphometry_records', fields, ('colony_id', 'measured_year'))
        day = datetime.fromisoformat(values.get('measured_date') or _now())
        year = measured_year if measured_year is not None else day.year
        _number(year, 1, 9999)
        if int(year) != year:
            raise ValueError('Год должен быть целым')
        values.update(colony_id=colony_id, measured_year=year,
                      measured_date=day.isoformat(), created_at=_now())
        payload = values.get('payload_json', '{}')
        if not isinstance(payload, str):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if not isinstance(json.loads(payload), dict):
            raise ValueError('Дополнительные данные должны быть словарём')
        values['payload_json'] = payload
        for k in ('sample_size', 'max_score', 'landmark_mode'):
            if k in values and (_number(values[k]) != int(values[k])):
                raise ValueError('Количество и баллы должны быть целыми')
        if 'total_score' in values:
            score = _number(values['total_score'], -100, int(values.get('max_score', 18)))
            if not score.is_integer():
                raise ValueError('Балл должен быть целым')
        for k in ('ci_mean', 'ci_std', 'dsa_mean', 'dsa_std', 'hi_mean', 'hi_std',
                  'breed_match_pct', 'hamuli_mean', 'extra_venation_pct'):
            if values.get(k) is not None:
                _number(values[k], -360 if k == 'dsa_mean' else 0,
                        100 if k.endswith('_pct') else None)
        return self._insert('morphometry_records', values)

    def list_morphometry_history(self, colony_id: int) -> list[dict]:
        return self._rows('SELECT * FROM morphometry_records WHERE colony_id=? ORDER BY measured_year DESC,id DESC', (colony_id,))

    def add_bonitation_record(self, colony_id: int, season_year=None, **fields) -> int:
        self._require_writable()
        values = self._fields('bonitation_records', fields, ('colony_id', 'season_year'))
        year = datetime.now().year if season_year is None else season_year
        if _number(year, 1, 9999) != int(year):
            raise ValueError('Год должен быть целым')
        compute_bonitation_360(values)
        values.update(colony_id=colony_id, season_year=year, created_at=_now())
        return self._insert('bonitation_records', values)

    def list_bonitation_history(self, colony_id: int) -> list[dict]:
        return self._rows('SELECT * FROM bonitation_records WHERE colony_id=? ORDER BY season_year DESC,id DESC', (colony_id,))

    def _father(self, line):
        if not line:
            return None
        # Только однозначная ссылка. Не угадываем семью по части имени.
        rows = self._rows('SELECT * FROM colonies WHERE name=? OR queen_number=?', (str(line), str(line)))
        if str(line).startswith('id:') and str(line)[3:].isdigit():
            return self.get_colony(int(str(line)[3:]))
        return rows[0] if len(rows) == 1 else None

    def get_pedigree_tree(self, colony_id: int, max_depth: int = 5) -> dict:
        if not 0 <= max_depth <= 10:
            raise ValueError('Глубина должна быть от 0 до 10')
        generations = [[] for _ in range(max_depth + 1)]
        cycles = []

        def walk(cid, depth, path):
            row = self.get_colony(cid)
            if not row:
                return None
            node = dict(row, depth=depth, mother=None, father=None, cycle=cid in path)
            generations[depth].append(dict(id=cid, name=row['name'], father_line=row['father_line']))
            if node['cycle']:
                cycles.append(cid)
                return node
            if depth < max_depth:
                if row['mother_colony_id']:
                    node['mother'] = walk(row['mother_colony_id'], depth + 1, path | {cid})
                father = self._father(row['father_line'])
                if father:
                    node['father'] = walk(father['id'], depth + 1, path | {cid})
            return node

        tree = walk(colony_id, 0, set())
        return dict(root=tree, generations=[g for g in generations if g], cycles=cycles,
                    max_depth=max_depth)

    def assess_inbreeding(self, colony_id: int) -> dict:
        pedigree = self.get_pedigree_tree(colony_id, 5)
        if pedigree['root'] is None:
            if self.read_only:
                return {}
            raise ValueError('Семья не найдена')
        seen, seen_common, lines = {}, set(), {}
        estimate = 0.0
        # Идём от ближайших предков. Потомков ветки, уже пройденной
        # через того же общего предка, повторно в очередь не добавляем.
        pending = [pedigree['root']]
        while pending:
            next_generation = []
            for node in pending:
                cid, depth = node['id'], node['depth']
                if cid in seen:
                    if cid not in seen_common:
                        estimate += 100 * .5 ** (seen[cid] + depth + 1)
                        seen_common.add(cid)
                    continue
                seen[cid] = depth
                line = node['father_line'].strip().casefold()
                if line:
                    lines[line] = lines.get(line, 0) + 1
                next_generation.extend(parent for parent in (node['mother'], node['father']) if parent)
            pending = next_generation
        repeated_lines = [k for k, n in lines.items() if n > 1]
        if repeated_lines:
            estimate = max(estimate, 6.25)
        estimate = round(min(50., estimate), 2)
        records = self.list_bonitation_history(colony_id)
        spotted = next((r['brood_spotted_pct'] for r in records if r['brood_spotted_pct'] is not None), None)
        alerts = []
        risk = 'high' if estimate >= 12.5 else 'medium' if estimate else 'low'
        if seen_common or repeated_lines:
            alerts.append('В родословной повторяются предки или отцовские линии. Подберите неродственную линию.')
        if pedigree['cycles']:
            risk = 'high'
            alerts.append('В родословной цикл. Исправьте ссылки на родителей.')
        if spotted is not None and spotted >= 25:
            risk = 'high'
            alerts.append('Пестрота расплода от 25%: критический сигнал. Возможны диплоидные трутни и потери расплода до 50%. Причину нужно проверить.')
        elif spotted is not None and spotted >= 10:
            risk = 'high' if risk == 'high' else 'medium'
            alerts.append('Пестрота расплода 10-24,9%: возможен риск совпадения половых аллелей. Проверьте и болезни расплода.')
        if spotted is None:
            alerts.append('Пестрота расплода не измерена.')
        advice = 'Проверьте расплод и происхождение матки. Для обновления подберите неродственную племенную линию.' if risk != 'low' else 'Продолжайте записи по сезонам. Отсутствие найденных совпадений не доказывает отсутствие родства.'
        return dict(risk_level=risk, F_est=estimate, honey_loss_kg_est=round(.4 * estimate, 2),
                    brood_spotted_pct=spotted, alerts=alerts, advice_ru=advice,
                    approximate=True, repeated_ancestors=sorted(seen_common),
                    repeated_father_lines=repeated_lines)

    def assess_selection_plateau(self, colony_id: int) -> dict:
        row = self.get_colony(colony_id)
        if row is None:
            if self.read_only:
                return {}
            raise ValueError('Семья не найдена')
        chain, seen = [], set()
        while row and row['id'] not in seen and len(chain) < 1000:
            seen.add(row['id'])
            chain.append(row)
            row = self.get_colony(row['mother_colony_id']) if row['mother_colony_id'] else None
        closed = 1
        for younger, older in zip(chain, chain[1:]):
            a, b = younger['father_line'].strip().casefold(), older['father_line'].strip().casefold()
            if a and b and a != b:
                break
            closed += 1
        # Явно новая отцовская линия сбрасывает счётчик замкнутого отбора.
        outcross = len(chain) > 1 and closed < len(chain)
        generations = closed if outcross else max(closed, chain[0]['generation_num'] or 1)
        status = 'active' if generations <= 2 else 'warning' if generations <= 4 else 'plateau'
        advice = {'active': 'Отбор идёт в активной фазе',
                  'warning': 'Приближается селекционное плато (3-5 поколений по Малкову). Планируйте обновление крови',
                  'plateau': 'Селекционное плато: замкнутый массовый отбор исчерпал рост. Нужен приток свежей племенной крови / ауткроссинг'}[status]
        trends = {}
        gains = []
        for name, history, year, field in (
            ('morphometry', self.list_morphometry_history(colony_id), 'measured_year', 'total_score'),
            ('honey', self.list_bonitation_history(colony_id), 'season_year', 'honey_kg')):
            by_year = {}
            for r in history:
                if name == 'morphometry' and r.get('caste') == 'drone':
                    continue
                if r[field] is not None:
                    by_year.setdefault(r[year], r[field])
            vals = sorted(by_year.items())
            delta = vals[-1][1] - vals[0][1] if len(vals) >= 3 else None
            trends[name] = dict(years=len(vals), delta=delta,
                                flat_or_declining=delta <= 0 if delta is not None else None)
            if len(vals) >= 2 and vals[-1][1] > vals[0][1] and vals[-1][1] >= vals[-2][1]:
                label = 'морфометрия, баллы' if name == 'morphometry' else 'мёд, кг'
                gains.append(f'{vals[0][1]:g} -> {vals[-1][1]:g}, {label}')
        if status == 'plateau' and gains:
            status = 'active'
            advice = (f'Замкнутый отбор {generations} поколений, но показатели семьи продолжают расти '
                      f'({" | ".join(gains)}) - плато ещё не наступило, держите на контроле')
        return dict(status=status, generations=generations, advice_ru=advice, trends=trends,
                    outcross_detected=outcross, approximate=True,
                    note_ru='Оценка по записям. Новое название линии само по себе не доказывает неродственность.')

    assess_inbreeding_risk = assess_inbreeding
    detect_selection_plateau = assess_selection_plateau
    compute_bonitation_360 = staticmethod(compute_bonitation_360)
