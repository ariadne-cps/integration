#!/usr/bin/env python3
# Copyright 2026 Luca Geretti
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the D24 benchmark locally, one isolated configuration at a time."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

CONFIG = 'method,case,horizon,cap,configured_local_tolerance'.split(',')
BENCHMARK = CONFIG + (
    'status,reached,steps,shortened_steps,max_carried_reach_error,'
    'carried_endpoint_error,tube_widths,endpoint_widths,median_us,'
    'euler_adaptive_lipschitz_reduced,euler_adaptive_contraction_rejected,'
    'euler_fixed_lipschitz_rejected,euler_fixed_contraction_rejected,'
    'all_producer_retries').split(',')
FIELDS = BENCHMARK + ['runner_timeout_seconds', 'runner_exit_code']
NUMERICAL = {'complete', 'step_budget', 'uncertified', 'bounds', 'incomplete',
             'bounding_not_found'}
FAILURES = {'timeout', 'process_error', 'invalid_output'}


def log(message):
    print(message, file=sys.stderr, flush=True)


def key(row):
    return tuple(row[name] for name in CONFIG[:3])


def parse_csv(stream, fields):
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != fields:
        raise ValueError('unexpected CSV header')
    rows = list(reader)
    if any(set(row) != set(fields) or None in row.values() for row in rows):
        raise ValueError('malformed CSV row')
    return rows


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                     dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def save_csv(path, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def matches(row, args):
    return all(value is None or row[name] == value for name, value in
               [('method', args.method), ('case', args.case), ('horizon', args.horizon)])


def run_one(executable, config, timeout):
    command = [str(executable), '--method', config['method'], '--case', config['case'],
               '--horizon', config['horizon']]
    failed = dict.fromkeys(FIELDS, '')
    failed.update(config)
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f'  timeout after {timeout:g}s; no complete measurement')
        failed.update(status='timeout', runner_timeout_seconds=str(timeout))
        return failed
    if result.returncode:
        log(f'  worker exited with code {result.returncode}')
        failed.update(status='process_error', runner_exit_code=str(result.returncode))
        return failed
    try:
        rows = parse_csv(io.StringIO(result.stdout), BENCHMARK)
        if len(rows) != 1 or any(rows[0][name] != config[name] for name in CONFIG):
            raise ValueError('worker did not return exactly the requested configuration')
        row = rows[0]
        if row['status'] not in NUMERICAL or not math.isfinite(float(row['median_us'])) or float(row['median_us']) < 0:
            raise ValueError('invalid numerical status or timing')
        row.update(runner_timeout_seconds='', runner_exit_code='')
        return row
    except (ValueError, csv.Error) as error:
        log(f'  invalid worker output: {error}')
        failed['status'] = 'invalid_output'
        return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method')
    parser.add_argument('--case')
    parser.add_argument('--horizon', choices=['0.125', '0.5'])
    parser.add_argument('--timeout', type=float, metavar='SECONDS', help='limit per configuration, including profile and all samples')
    parser.add_argument('--resume', action='store_true', help='skip all recorded configurations, including terminal failures')
    args = parser.parse_args()
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('--timeout must be finite and positive')
    executable = args.executable.resolve(strict=True)
    output = args.output.resolve()
    manifest = output.with_name(output.name + '.meta.json')
    listing = subprocess.run([str(executable), '--list'], stdout=subprocess.PIPE,
                             text=True, check=True)
    configs = parse_csv(io.StringIO(listing.stdout), CONFIG)
    inventory = {key(row): row for row in configs}
    if len(configs) != 140 or len(inventory) != len(configs):
        raise ValueError('expected 140 unique D24 configurations')
    selected = [row for row in configs if matches(row, args)]
    if not selected:
        raise ValueError('no matching configurations')
    identity = {'schema': 1, 'executable_sha256': digest(executable), 'inventory': configs}
    rows = []
    if args.resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding='utf-8')) != identity:
            raise ValueError('resume requires the original executable and matching manifest')
        if output.exists():
            with output.open(encoding='utf-8', newline='') as handle:
                rows = parse_csv(handle, FIELDS)
    else:
        if output.exists() or manifest.exists():
            raise ValueError('output already exists: use --resume or a new output file')
        atomic_write(manifest, lambda handle: json.dump(identity, handle, indent=2))
    done = set()
    for row in rows:
        k = key(row)
        if (k in done or k not in inventory or any(row[name] != inventory[k][name] for name in CONFIG)
                or row['status'] not in NUMERICAL | FAILURES):
            raise ValueError('invalid or duplicate recorded configuration')
        done.add(k)
    if not output.exists():
        save_csv(output, rows)
    pending = [row for row in selected if key(row) not in done]
    log(f'[campaign] {len(selected)} selected; {len(selected)-len(pending)} already recorded; {len(pending)} pending')
    for index, config in enumerate(pending, 1):
        log(f'[campaign {index}/{len(pending)}] ' + ' / '.join(key(config)))
        row = run_one(executable, config, args.timeout)
        rows.append(row)
        save_csv(output, rows)
        log(f'  saved: {row["status"]}; {len(rows)}/{len(configs)} configurations recorded')
    return int(any(row['status'] in FAILURES for row in rows if matches(row, args)))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log('Interrupted; previously committed CSV rows are preserved. Resume with --resume.')
        sys.exit(130)
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError) as error:
        log(f'P3 campaign: {error}')
        sys.exit(2)
