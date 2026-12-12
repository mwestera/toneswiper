"""
Analysis of measurement logs (toneswiper --measure), as used for the LREC paper: specific to that study (e.g., tier
names '<transcriber>-<transcribed>', roles 'giver'/'follower', annotators 'mw'/'ar').

    python scripts/analyze_measurements.py measurements/*.log

Reads both log formats: the current one (see toneswiper/measurements.py) is first translated into the old one
(see measurement_logs.py), so that the analysis itself is unchanged.
"""
import pandas
import argparse
import json
import datetime
import os
import re
from functools import reduce
import logging
import itertools
import htmlreport
import pandas as pd

import seaborn
import matplotlib.pyplot as plt
from collections import Counter

import measurement_logs


pandas.set_option('display.float_format', '{:.2f}'.format)

FILENAME_DATETIME_FORMAT = "%Y%m%d_%H%M%S"
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S,%f"

ms = datetime.timedelta(milliseconds=1)
s = datetime.timedelta(seconds=1)

BUBBLE_REGEX = re.compile(r'TextBubble\(([*%!?\w]*), (\d\.\d+), (\d+).*')


def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('file', nargs='+')
    argparser.add_argument('--debug', action='store_true')

    args = argparser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    transcription_events_df, transcriptions, sound_durations = collect_all_data(args.file)

    annotators = transcription_events_df['transcriber'].unique()
    annotator_pairs = itertools.combinations(annotators, 2)

    for a, b in annotator_pairs:  # TODO This won't quite generalize yet.


        print('left:', a, 'right:', b)
        all_categorized_alignments = []
        n_session = 0
        n_soundfile = 0
        audio_time_cumulative = datetime.timedelta(0)

        for file, data in transcriptions.items():

            sound_duration = sound_durations[file]

            n_soundfile += 1
            for role in ['giver', 'follower']:
                if not (a in data and b in data):
                    continue
                events1 = data[a][role]
                events2 = data[b][role]

                aligned = greedy_align(events1, events2)

                # aligned = remove_plausible_backchannels(aligned)  # doesn't really 'help'.
                # aligned = remove_initial_boundaries(aligned)

                # print_alignment(aligned)
                categorized = categorize_misalignments(aligned)
                for cat in categorized:
                    cat['sound_file'] = file
                    cat['transcribed'] = role
                    cat['transcriber1'] = a
                    cat['transcriber2'] = b
                    cat['session_n'] = n_session
                    cat['sound_file_n'] = n_soundfile
                    cat['audio_time_cumulative'] = audio_time_cumulative + datetime.timedelta(milliseconds=cat['position'])

                all_categorized_alignments.extend(categorized)

                n_session += 1

            audio_time_cumulative += datetime.timedelta(milliseconds=sound_duration)

    transcription_events_df = transcription_events_df.dropna(subset=['audio_time_cumulative', 'transcription_time_cumulative'])

    categorized_alignments_df = pandas.DataFrame(all_categorized_alignments)
    scores_overall, types_overall = evaluate_categorized_alignments(categorized_alignments_df)

    categorized_alignments_df['audio_time_cumulative'] = pandas.to_timedelta(categorized_alignments_df['audio_time_cumulative'])


    categorized_alignments_df['time_delta'] = pandas.to_timedelta(categorized_alignments_df['audio_time_cumulative'], unit='milliseconds')
    df = categorized_alignments_df.set_index('time_delta').sort_index()

    df['same'] = (df['type'] == '=').astype(int)
    df['same_placement'] = (~df['type'].isin(['*/-', '%/-'])).astype(int)

    df['events_per_s'] = (
        df['same_placement'].rolling(window='5s').sum() / 5
    )
    densities_for_scatter = []
    for i, row in transcription_events_df.iterrows():
        t = row['audio_time_cumulative']
        for t1, t2, d in zip(df.index, df.index[1:], df['events_per_s']):
            if t1 <= t < t2:
                densities_for_scatter.append(d)
                break
        else:
            densities_for_scatter.append(None)
    transcription_events_df['events_per_s'] = densities_for_scatter
    # transcription_events_df['normalized_transcription_rate'] = transcription_events_df['transcription_rate'] / transcription_events_df['events_per_s']

    # TODO: How to do this? I have: transcription_duration and transcription_density. So rolling average of density/transcription_time
    # df_for_scatter['transcription_rate'] = df_for_scatter['transcription_time_cumulative'] / df_for_scatter['audio_time_cumulative']  # second per second * event per second

    transcription_events_df['audio_time_cumulative'] = transcription_events_df['audio_time_cumulative'].dt.total_seconds() / 60
    transcription_events_df['transcription_time_cumulative'] = transcription_events_df['transcription_time_cumulative'].dt.total_seconds() / 60

    df['at_least_one_final_boundary'] = [l in ['H%', 'L%', '%'] or r in ['H%', 'L%', '%'] for l, r in zip(df['left'], df['right'])]
    df['two_boundaries'] = ['%' in l and '%' in r for l, r in zip(df['left'], df['right'])]
    df['at_least_one_accent'] = ['*' in l or '*' in r for l, r in zip(df['left'], df['right'])]
    df['two_accents'] = ['*' in l and '*' in r for l, r in zip(df['left'], df['right'])]

    df['same_given_accent'] = [b if a else float('nan') for a, b in zip(df['at_least_one_accent'], df['same'])]
    df['same_given_final_boundary'] = [b if a else float('nan') for a, b in zip(df['at_least_one_final_boundary'], df['same'])]

    df['proportion_same'] = (
        df['same']
        .rolling(f'{20.0}s')
        .mean()
    )
    df['proportion_same_placement'] = (
        df['same_placement']
        .rolling(f'{20.0}s')
        .mean()
    )
    df['proportion_same_given_accent'] = (
        df['same_given_accent']
        .rolling(f'{20.0}s')
        .mean()
    )
    df['proportion_same_given_final_boundary'] = (
        df['same_given_final_boundary']
        .rolling(f'{20.0}s')
        .mean()
    )

    df = df.reset_index(drop=False)
    df['audio_time_cumulative'] = (
        df['audio_time_cumulative'].dt.total_seconds() / 60
    )

    with htmlreport.wrap():

        print(transcription_events_df.groupby(['sound_file', 'transcriber'])[
                  ['transcription_time_cumulative', 'audio_time_cumulative']].max())

        print(transcription_events_df.groupby(['sound_file', 'transcriber', 'transcribed'])[
                  ['time']].max())

        print('Number of transcriptions:')
        total_audio_time_ms = 0
        n_events_total_mw = 0
        n_events_total_ar = 0

        transcription_times_mw = [25.34, 44.13, 77.29, 114.63, 134.01]
        transcription_times_mw = [transcription_times_mw[0]] + [transcription_times_mw[i] - transcription_times_mw[i-1] for i in range(1, 5)]
        transcription_times_ar = [40.68, 83.57, 130.97, 182.96, 220.68]
        transcription_times_ar = [transcription_times_ar[0]] + [transcription_times_ar[i] - transcription_times_ar[i-1] for i in range(1, 5)]

        print(sound_durations)
        for (file, data), (key, sound_duration), tr_time_mw, tr_time_ar in zip(transcriptions.items(), sound_durations.items(), transcription_times_mw, transcription_times_ar):
            n_events_mw = len(data['mw']['giver']) + len(data['mw']['follower'])
            n_events_ar = len(data['ar']['giver']) + len(data['ar']['follower'])
            n_events_avg = (n_events_mw + n_events_ar) / 2
            total_audio_time_ms += sound_duration
            sound_duration_s = sound_duration / 1000
            sound_duration_min = sound_duration_s / 60
            rate_mw = n_events_mw / sound_duration_s
            rate_ar = n_events_ar / sound_duration_s
            rate_avg = n_events_avg / sound_duration_s

            timerate_mw = tr_time_mw / sound_duration_min
            timerate_ar = tr_time_ar / sound_duration_min
            timerate_avg = (timerate_mw +  timerate_ar) / 2

            n_events_total_mw += n_events_mw
            n_events_total_ar += n_events_ar

            print(f'### {file=}')
            print(f'{n_events_mw=}, {n_events_ar=}, {n_events_avg=}, {sound_duration_min=:.2f}')
            print(f'{rate_mw=:.2f}, {rate_ar=:.2f}, {rate_avg=:.2f}')
            print(f'{timerate_mw=:.2f}, {timerate_ar=:.2f}, {timerate_avg=:.2f}')

        total_audio_time_s = total_audio_time_ms / 1000
        total_audio_time_min = total_audio_time_s / 60

        rate_avg = ((n_events_total_mw + n_events_total_ar) / 2) / total_audio_time_s
        print(f'{rate_avg=:.2f}, {total_audio_time_min=:.2f}')
        n_events_total_avg = (n_events_total_mw + n_events_total_ar) / 2
        print(f'{n_events_total_mw=}, {n_events_total_ar=}, {n_events_total_avg=}')
        print('total events from alignment:', len(categorized_alignments_df))

        transcription_time_min_mw = 134.01
        transcription_time_min_ar = 220.68
        transcription_time_min_avg = (transcription_time_min_mw + transcription_time_min_ar) / 2
        time_rate_mw = transcription_time_min_mw / total_audio_time_min
        time_rate_ar = transcription_time_min_ar / total_audio_time_min
        time_rate_avg = transcription_time_min_avg / total_audio_time_min

        event_rate_mw = n_events_total_mw / (transcription_time_min_mw * 60)
        event_rate_ar = n_events_total_ar / (transcription_time_min_ar * 60)
        event_rate_avg = (event_rate_mw + event_rate_ar) / 2

        print(f'minute per minute: {time_rate_mw=:.2f}, {time_rate_ar=:.2f}, {time_rate_avg=:.2f}')
        print(f'events per s: {event_rate_mw=:.4f}, {event_rate_ar=:.4f}, {event_rate_avg=:.4f}')
        print(f's per event: {1/event_rate_mw=:.4f}, {1/event_rate_ar=:.4f}, {1/event_rate_avg=:.4f}')

        print(f"{df['same'].sum()=}, {df['same_placement'].sum()=}")

        print('## Progress')
        fig, ax1 = plt.subplots(figsize=(10, 6))

        seaborn.lineplot(transcription_events_df, x='audio_time_cumulative', y='transcription_time_cumulative', hue='sound_file', style='transcriber', ax=ax1)
        ax1.set_ylabel("Cumulative time transcribing (min)")
        ax1.set_xlabel("Cumulative audio duration (min)")
        # ax1.set_ylim(0, 120)

        ax2 = ax1.twinx()
        seaborn.lineplot(
            data=df,
            x='audio_time_cumulative',
            y='proportion_same_placement',
            linewidth=2,
            alpha=.4,
            label="detected by both",
            # linestyle=':',
            ax=ax2
        )
        seaborn.lineplot(
            data=df,
            x='audio_time_cumulative',
            y='proportion_same',
            linewidth=2,
            alpha=.4,
            label="transcribed identically by both",
            # linestyle=':',
            ax=ax2
        )
        seaborn.lineplot(
            data=df,
            x='audio_time_cumulative',
            y='proportion_same_given_accent',
            linewidth=2,
            alpha=.4,
            label="transcribed identically, given accent",
            # linestyle=':',
            ax=ax2
        )
        seaborn.lineplot(
            data=df,
            x='audio_time_cumulative',
            y='proportion_same_given_final_boundary',
            linewidth=2,
            alpha=.4,
            label="transcribed identically, given final boundary",
            # linestyle=':',
            ax=ax2
        )
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("Rate")
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')
        plt.title("")
        plt.tight_layout()

        plt.show()

        categorized_alignments_df['left'] = categorized_alignments_df['left'].fillna('').astype(str).str.replace('?', '').str.strip().str.replace('-', '').str.strip()
        categorized_alignments_df['right'] = categorized_alignments_df['right'].fillna('').astype(str).str.replace('?', '').str.strip().str.replace('-', '').str.strip()



        print('## Confusion matrix')

        order = ['', '%L', '%H', 'L%', 'H%', '%', 'H*', 'H*L', 'L*HL', 'L*H', '!H*L', '!H*', 'H*!H', 'H*LH', 'L*'] # , 'H', 'L', 'LH']
        conf_mat = pd.crosstab(categorized_alignments_df['right'], categorized_alignments_df['left'], rownames=['mw'], colnames=['ar']).reindex(index=order, columns=order, fill_value=0)

        annot_mat = conf_mat.astype(str)
        annot_mat[conf_mat == 0] = ""

        # Plot with seaborn heatmap
        plt.figure(figsize=(6, 6))
        ax = seaborn.heatmap(conf_mat, annot=annot_mat, fmt='', cmap='Blues', cbar=False, linewidths=0.7, square=True, linecolor='darkgray',annot_kws={"size": 12})
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        # plt.tick_params(left=False, bottom=False, labelsize=10)
        plt.tick_params(labelsize=12)

        ax.set_xticklabels(ax.get_xticklabels(), fontweight='bold', rotation=30, ha='left', va='bottom', y=0.98)
        ax.set_yticklabels(ax.get_yticklabels(), fontweight='bold')

        ax.set_xlabel('')
        ax.set_ylabel('')

        for _, spine in ax.spines.items():
            spine.set_visible(True)
            spine.set_linewidth(1.0)
            spine.set_edgecolor('darkgray')

        plt.show()

        # print('## Error types')  ## No added value
        # agreements_df = scores_per_session_df.loc[scores_per_session_df.index.str.startswith('agreement')]
        # seaborn.barplot(agreements_df, x='metric', y='value', hue='sound_file_n', errorbar=None)
        # plt.show()

        print('## Error types overall')
        print(types_overall)

        print('## Overall scores')
        print(scores_overall)

        print(flush=True)

    # TODO confusion table!
    # TODO somehow extract a 'minutes per minute' kinda rate and how it changes.
    # TODO lineplot of error category freqs and diff_mean across all sessions in time.

MAX_BACKCHANNEL_DURATION = 400
initial_boundaries = ['%H', '%L']
final_boundaries = ['H%', 'L%', '%']

def remove_plausible_backchannels(aligned):
    indices_for_removal = []
    j = None
    for i, (time, e1, e2) in enumerate(aligned):
        if j is not None and i <= j:
            continue
        if e1 is None or e2 is None:
            continue
        l1 = e1[1].strip('?')
        l2 = e2[1].strip('?')
        if l1 in initial_boundaries and l2 in initial_boundaries:
            for j in range(i+1, i+3):
                end_time, end_e1, end_e2 = aligned[j]
                if end_time - time > MAX_BACKCHANNEL_DURATION:
                    continue
                if end_e1 is None or end_e2 is None:
                    continue
                if end_e1[1].strip('?') in final_boundaries and end_e2[1].strip('?') in final_boundaries:
                    break
            else:
                j = None
        if j is not None:
            logging.info(f'Removing: {aligned[i:j+1]}')
            indices_for_removal.extend(range(i, j+1))
    filtered = [aligned[i] for i in range(len(aligned)) if i not in indices_for_removal]
    return filtered


def remove_initial_boundaries(aligned):
    result = []
    for (time, e1, e2) in aligned:
        if e1 is None and e2[1].strip('?') in initial_boundaries:
            continue
        if e2 is None and e1[1].strip('?') in initial_boundaries:
            continue
        if e1 is not None and e2 is not None and e1[1].strip('?') in initial_boundaries and e2[1].strip('?') in initial_boundaries:
            continue
        result.append((time, e1, e2))
    return result


def evaluate_categorized_alignments(alignments: pandas.DataFrame):
    deltas = alignments['delta']
    good_deltas = alignments.loc[alignments['type'] == '=']['delta']
    alignments['left'] = [t if t is not None else '-' for t in alignments['left']]
    alignments['right'] = [t if t is not None else '-' for t in alignments['right']]
    types = alignments.groupby('type').agg(
        frequency=('type', lambda x: len(x)/len(alignments)),
        examples=('left', lambda x: '; '.join(f'{a} ({b/len(alignments):.2f})' for a, b in Counter('/'.join(sorted(t)) for t in zip(x, alignments.loc[x.index, 'right'])).most_common()))
    ).reset_index()

    types = types.sort_values(by='frequency', ascending=False).set_index('type', drop=True)

    alignments['correct'] = [t == '=' for t in alignments['type']]
    alignments['at_least_one_boundary'] = [l.strip('?') in ['H%', 'L%', '%'] or r.strip('?') in ['H%', 'L%', '%'] for l, r in zip(alignments['left'], alignments['right'])]
    alignments['two_boundaries'] = ['%' in l and '%' in r for l, r in zip(alignments['left'], alignments['right'])]
    alignments['at_least_one_accent'] = ['*' in l or '*' in r for l, r in zip(alignments['left'], alignments['right'])]
    alignments['two_accents'] = ['*' in l and '*' in r for l, r in zip(alignments['left'], alignments['right'])]

    # TODO Improve this code so I can apply it using groupby...
    scores = {
        'agreement': types.loc['=']['frequency'],
        'agreement_placement': 1.0 - types.loc['*/-']['frequency'] - types.loc['%/-']['frequency'],
        'agreement_%': (alignments['correct'] & alignments['at_least_one_boundary']).sum() / alignments['at_least_one_boundary'].sum(),
        'agreement_%_placement': (alignments['two_boundaries'] & alignments['at_least_one_boundary']).sum() / alignments['at_least_one_boundary'].sum(),
        'agreement_*': (alignments['correct'] & alignments['at_least_one_accent']).sum() / alignments['at_least_one_accent'].sum(),
        'agreement_*_placement': (alignments['two_accents'] & alignments['at_least_one_accent']).sum() / alignments['at_least_one_accent'].sum(),
        'diff_mean': float(good_deltas.abs().mean()),
        'diff_std': float(good_deltas.abs().std()),
        'diff_signed_mean': float(good_deltas.mean()),
        'diff_mean_all': float(deltas.abs().mean()),
        'diff_std_all': float(deltas.abs().std()),
        'diff_signed_mean_all': float(deltas.mean()),
    }

    scores = pandas.DataFrame({'metric': scores.keys(), 'value': scores.values()}).set_index('metric', drop=True)
    return scores, types


def categorize_misalignments(aligned: list[tuple]) -> list[dict]:
    categorized = []
    for time, e1, e2 in aligned:
        if e1 is None:
            t2, l2 = e2
            eval = {'type': None, 'left': e2[1], 'right': None, 'position': time, 'delta': None}
            if '%' in l2:
                eval['type'] = '%/-'
            elif '*' in l2:
                eval['type'] = '*/-'
        elif e2 is None:
            t1, l1 = e1
            eval = {'type': None, 'left': None, 'right': e1[1], 'position': time, 'delta': None}
            if '%' in l1:
                eval['type'] = '%/-'
            elif '*' in l1:
                eval['type'] = '*/-'
        else:
            t1, l1 = e1
            t2, l2 = e2
            delta = t1-t2
            eval = {'type': None, 'left': l1, 'right': l2, 'position': time, 'delta': delta}
            l1 = l1.replace('?', '')
            l2 = l2.replace('?', '')
            if l1 == l2:
                eval['type'] = '='
            elif l1.startswith('%') and l2.startswith('%'):
                eval['type'] = '%H/%L'
            elif (l1 == '%' and l2 == 'H%') or (l1 == 'H%' and l2 == '%'):
                eval['type'] = 'H%/%'
            elif (l1 == 'H%' and l2 == 'L%') or (l2 == 'H%' and l1 == 'L%'):
                eval['type'] = 'H%/L%'
            elif (l1 == '%' and l2 == 'L%') or (l1 == 'L%' and l2 == '%'):
                eval['type'] = 'L%/%'
            elif (l1.replace('H*', '!H*') == l2) or (l2.replace('H*', '!H*') == l1):
                eval['type'] = 'downstep?'
            elif (l1 == 'H*L' and l2 == 'L*HL') or (l2 == 'H*L' and l1 == 'L*HL'):
                eval['type'] = 'delay?'
            elif l1 == 'H*LH' or l2 == 'H*LH':
                eval['type'] = 'rfr?'
            elif (l1.strip('!').startswith('H*') and l2.strip('!').startswith('H*')) or (l1.strip('!').startswith('L*H') and l2.strip('!').startswith('L*H')):
                eval['type'] = 'H*(L?)'
            elif l1.startswith('L*') and l2.startswith('L*'):
                eval['type'] = 'L*(H?)'
            elif ('L*' == l1 and 'H*' == l2) or ('L*' == l2 and 'H*' == l1):
                eval['type'] = 'H*/L*'
            elif 'H*' in l1 and 'H' in l2 and '*' in l2:
                eval['type'] = '?H?*'
            elif '*' in l1 and '*' in l2:
                eval['type'] = '?*?'
            elif ('*' in l1 and '%' in l2) or ('*' in l2 and '%' in l1):
                eval['type'] = '*/%'
            else:
                eval['type'] = '???'
        categorized.append(eval)

    return categorized


def print_alignment(aligned: list[tuple]):
    for time, e1, e2 in aligned:
        label1 = '  ' if e1 is None else e1[1]
        label2 = '  ' if e2 is None else e2[1]
        if e1 is not None and e2 is not None:
            delta = e1[0] - e2[0]
            deltastr = f'   ({delta})'
        else:
            deltastr = ''
        print(f'{time:<10}: {label1:>10} -- {label2:<10}{deltastr}')


def greedy_align(events1, events2):

    pairings = {}
    available1 = list(range(len(events1)))
    available2 = list(range(len(events2)))

    grid = [(100, f) for f in [.1, .2]] + [(150, f) for f in [.1, .2, .3]] + [(200, f) for f in [.1, .2, .3, .4]] + [(300, f) for f in [.1, .2, .3, .4, .5, .6, .7, .8]] # + [(400, f) for f in [.1, .2, .3, .4, .5, .6, .7, .8]]

    for dist_threshold, string_threshold in grid:
        for i1, e1 in enumerate(events1):
            if i1 not in available1:
                continue
            candidates = sorted([
                (abs(e1[0]-e2[0]), i2, e2) for i2, e2 in enumerate(events2) if
                i2 in available2 and
                todi_edit_distance(e1[1], e2[1]) <= string_threshold and
                not ((prev_i2 := pairings.get(i1-1, None)) and i2 < prev_i2) and
                abs(e1[0] - e2[0]) < dist_threshold
                ], key=lambda x: x[0])
            if not candidates:
                continue
            closest_distance, i2, e2 = candidates[0]
            pairings[i1] = i2
            available1.remove(i1)
            available2.remove(i2)

    pairlist = pairings_dict_to_pairlist(pairings, events1, events2)

    return pairlist


def pairings_dict_to_pairlist(pairings, events1, events2):
    i1 = 0
    i2 = 0

    pairlist = []

    while i1 < len(events1) and i2 < len(events2):
        e1 = events1[i1]
        e2 = events2[i2]

        if paired_i2 := pairings.get(i1):
            if i2 < paired_i2:
                pairlist.append([None, e2])
                i2 += 1
                continue
            else:
                pairlist.append([e1, e2])
                i1 += 1
                i2 += 1
        else:
            pairlist.append([e1, None])
            i1 += 1

    to_sort = [(int(mean(e[0] for e in (a, b) if e is not None)), a, b) for a, b in pairlist]
    pairlist = sorted(to_sort, key=lambda x: x[0])

    return pairlist


def mean(l):
    l = list(l)
    return sum(l) / len(l)


todi_distances = {
    # easily confused
    ('H*L', 'H*', '!H*L', '!H*', 'L*HL'): .2,
    ('%H', '%L'): .2,
    ('H%', '%'): .3,

    ('L*', '!H*'): .4,
    ('L*HL', 'L*H'): .4,

    # only plausibly confused in certain contexts, or typos
    ('H*!H', 'H*'): .5,
    ('H*!H', '!H*'): .5,

    ('L*', 'H*'): .6,
    ('H*L', 'L*H'): .6,
    ('L%', 'H%'): .6,

    # only plausibly confused in certain contexts, or as typos
    ('L%', '%'): .7,
    ('%H', 'H%'): .7,
    ('%L', 'L%'): .7,
    ('H*L', 'L%'): .7,
    ('L*H', 'H%'): .7,
    ('%H', 'H*'): .7,

    ('%H', 'H*L'): .8,
    ('L*H', '%'): .8,
}

_todi_distances = {}
for key, value in todi_distances.items():
    for a in key:
        for b in key:
            if a != b:
                _todi_distances[(a, b)] = min(value, _todi_distances.get((a, b), 1.0))

def todi_edit_distance(s1, s2):
    s1 = s1.replace('?', '')
    s2 = s2.replace('?', '')
    if s1 == s2:
        return 0.0
    if s1 == '' or s2 == '':
        return 0.8
    dist = _todi_distances.get((s1, s2), 1.0)
    if '*' in s1 and '*' in s2:
        dist = min(0.8, dist)
    return dist

def read_measurement_file(path):
    with open(path, 'r') as file:
        logging.info(f'Reading {path}')
        rows = []
        for line in file:
            timestamp, data_str = line.split('] ', maxsplit=1)
            row = json.loads(data_str)
            row["time"] = datetime.datetime.strptime(timestamp.lstrip('['), DATETIME_FORMAT)
            rows.append(row)
        if measurement_logs.is_v2(rows):
            rows = measurement_logs.v2_to_v1(rows)
        assert rows[0]["action"] == "main", f'{path}'
        assert rows[-1]["action"] == "ToneSwiperWindow.save" or rows[-2]["action"] == "ToneSwiperWindow.save", f'{path}'
        tier = rows[0]["arguments"]["textgrid"]
    return rows, tier


def remove_long_inactive_pauses(rows):

    time_spent_inactive_threshold = 10*s

    newrows = []

    time_spent_inactive_thus_far = datetime.timedelta(milliseconds=0)
    is_currently_paused = False
    for prev_row, row in zip(rows, rows[1:]):
        newrow = {**row}
        if is_currently_paused:
            time_since_last_row = row["time"] - prev_row["time"]
            if time_since_last_row > time_spent_inactive_threshold:
                time_spent_inactive_thus_far += time_since_last_row
        newrow["time"] -= time_spent_inactive_thus_far
        newrows.append(newrow)

        if row["action"] == "AudioPlayer.toggle_play_pause_manual":
            is_currently_paused = not is_currently_paused

    return newrows


def merge_adjacent_actions(rows):

    seek_actions = ["AudioPlayer.seek_backward", "AudioPlayer.seek_forward"]
    playback_rate_actions = ["AudioPlayer.increase_playback_rate", "AudioPlayer.decrease_playback_rate"]

    def merge_rows(row1, row2):
        # TODO: Also merge AudioPlayer.increase_playback_rate and AudioPlayer.increase_ghost_delay (and decrease)
        dtime = row2["time"] - row1["time"]
        action1 = row1["action"]
        action2 = row2["action"]
        if 'contextMenuEvent' in action1 or 'contextMenuEvent' in action2:
            logging.debug(f'not merging: {action1}, {action2}')
            return row1, row2
        if action1 in playback_rate_actions and action2 in playback_rate_actions and row1["result"] is not None and row2["result"] is not None:
            logging.debug(f'merging: {action1}, {action2} -> {action2}')
            return row2,
        if action1 in seek_actions and action2 in seek_actions:
            row = {**row2, 'action': 'AudioPlayer.seek'}
            logging.debug(f'merging: {action1}, {action2} --> {row["action"]}')
            return row,
        if action1 == action2 == "TranscriptionPanel.manualScrollContentsBy" and dtime < 100*ms:
            logging.debug(f'merging: {action1}, {action2} --> {action2}')
            return row2,
        if "register_mouse_move" in action1 and "register_mouse_move" in action2 and dtime < 100*ms:
            logging.debug(f'merging: {action1}, {action2} --> {action2}')
            return row2,
        if "register_mouse_move" in action1 and "focusOutEvent" in action2:
            logging.debug(f'merging: {action1}, {action2} --> {action1}')
            return row1,
        if "register_mouse_move" in action1 or "register_mouse_move" in action2:
            logging.debug(f'not merging: {action1}, {action2}')
            return row1, row2
        if "register_shift_left_right" in action1 and "register_shift_left_right" in action2:
            match1 = BUBBLE_REGEX.match(action1)
            match2 = BUBBLE_REGEX.match(action2)
            if match1.group(3) != match2.group(3):
                logging.debug(f'not merging: {action1}, {action2}')
                return row1, row2
            logging.debug(f'merging: {action1}, {action2}')
            row = {**row2, "label": match2.group(1)}
            return row,
        no_merge = ["contextMenuEvent", "register_mouse_move", "register_shift_left_right"]
        if (match1 := BUBBLE_REGEX.match(action1)) and (match2 := BUBBLE_REGEX.match(action2)) and not any(m in action1 or m in action2 for m in no_merge):
            if match1.group(3) != match2.group(3):
                logging.debug(f'not merging: {action1}, {action2}')
                return row1, row2
            pre, post = match1.group(1), match2.group(1)
            if pre == post:
                logging.debug(f'merging: {action1}, {action2} --> {action1}')
                return row1,
            else:
                if 'before' in row1:
                    pre = row1['before']
                row = {**row2, "before": pre, "after": post, "rel_x": float(match2.group(2))}
                logging.debug(f'merging: {action1}, {action2} --> {action2}')
                return row,
        logging.debug(f'not merging: {action1}, {action2}')
        return row1, row2

    def merge_rows2(row1, row2):
        action1 = row1["action"]
        action2 = row2["action"]
        no_merge = ["contextMenuEvent", "register_mouse_move", "register_shift_left_right"]
        if action1.startswith("TextBubbleScene.new_item_from_doubleclick") and action2.startswith("TextBubble(") and not any(w in action2 for w in no_merge):
            row = {**row1, "label": row2.get('after', None), "rel_x": row2.get('rel_x', None)}
            return row,
        logging.debug(f'not merging: {action1}, {action2}')
        return row1, row2

    rows_to_reduce = [(row,) for row in rows]

    rows_merged = list(reduce(lambda rows1, rows2: rows1[:-1] + merge_rows(rows1[-1], rows2[0]), rows_to_reduce))

    rows_to_reduce2 = [(row,) for row in rows_merged]
    rows_merged2 = list(reduce(lambda rows1, rows2: rows1[:-1] + merge_rows2(rows1[-1], rows2[0]), rows_to_reduce2))

    return rows_merged2


def collect_all_data(paths):
    paths_sorted = sorted(paths, key=lambda x: datetime.datetime.strptime(os.path.basename(x).split('.')[0], FILENAME_DATETIME_FORMAT))

    collected_data = []
    transcriptions = {}

    settings = {
        "sound_file": None,
        "sound_duration": None,
        "sound_framerate": 16000,  # default for backwards comp
        "sound_start_time": None,
        "playback_rate": 1.0,
        "ghost_delay": 500,
        "while_paused": False,
    }

    sound_durations = {}

    soundfile_to_n = {}
    session_to_n = {}

    # TODO: Evt. 20251018_163825.log oprekken tot 15min.

    transcriber_to_session = {}

    for path in paths_sorted:
        rows, transcribed = read_measurement_file(path)
        transcriber, transcribed = transcribed.split('-')

        settings.update(
            {"transcriber": transcriber,
             "transcribed": transcribed,}
        )

        logging.info(f'Initial: {len(rows)=}')

        rows = remove_long_inactive_pauses(rows)
        logging.info(f'Removed pauses: {len(rows)=}')

        if '20251018_163825.log' in path:  # Forgot to --measure, but it was 16 minutes instead of the 12 of the re-run, so add 4 minutes evenly
            for n, row in enumerate(rows):
                newtime = row['time'] + datetime.timedelta(minutes=n*(4/len(rows)))
                row['time'] = newtime

        rows = merge_adjacent_actions(rows)
        logging.info(f'Merged: {len(rows)=}')

        rough_text_bubbles = []
        currently_paused_since = None

        for i, row in enumerate(rows):

            settings["while_paused"] = currently_paused_since is not None

            action = None

            if row["action"] == "ToneSwiperWindow.load_sound_by_index" and row["result"] is not None:

                soundfile = os.path.basename(row["result"]["path"])

                settings.update({
                    "sound_file": soundfile,
                    "sound_file_n": soundfile_to_n.setdefault(soundfile, len(soundfile_to_n)),
                    "session_n": session_to_n.setdefault((soundfile, transcriber, transcribed), len(session_to_n)),
                    "sound_duration": row["result"]["duration"],
                    "sound_framerate": row["result"].get("framerate", 16000),  # for backwards comp
                    "sound_start_time": row["time"],
                    "while_paused": False,
                })
                action = {
                    "action": "load_sound",
                }

                sound_durations[soundfile] = settings["sound_duration"]

            row["time"] -= settings["sound_start_time"]

            if row["action"] in ["AudioPlayer.increase_playback_rate", "AudioPlayer.decrease_playback_rate"]:
                old_playback_rate, new_playback_rate = settings["playback_rate"], row["result"]
                if new_playback_rate is None:
                    continue
                settings["playback_rate"] = round(new_playback_rate, 1)
                settings["ghost_delay"] = round(settings["ghost_delay"] / (new_playback_rate / old_playback_rate))
                action = {
                    "action": "change_playback_rate",
                }
            elif row["action"] in ["AudioPlayer.increase_ghost_delay", "AudioPlayer.decrease_ghost_delay"]:
                settings["ghost_delay"] = round(row["result"])
                action = {
                    "action": "change_ghost_delay",
                }
            elif row["action"] == "AudioPlayer.toggle_play_pause_manual":
                if currently_paused_since is not None:
                    pause_duration = row["time"] - currently_paused_since
                    action = {
                        "action": "pause",
                        "duration": pause_duration,
                    }
                    currently_paused_since = None
                else:
                    currently_paused_since = row["time"]
            elif row["action"] == "TranscriptionPanel.add_transcription":
                label = row["arguments"]["text"]
                action = {
                    "action": "add_transcription",
                    "position": int(row["arguments"]["time_ms"] * settings['sound_duration']),
                    "label": label,
                    "method": row.get("method", "hotkey"),  # 'gesture' in (translated) new logs
                }
                rough_text_bubbles.append(label)
            elif row["action"] == "TextBubbleScene.new_item_from_doubleclick":
                if (label := row.get("label", None)) and (rel_x := row.get("rel_x", None)):
                    action = {
                        "action": "add_transcription",
                        "position": int(rel_x * settings['sound_duration']),
                        "label": label,
                        "method": "mouse",
                    }
                    rough_text_bubbles.append(label)
            elif row["action"].startswith("TextBubble") and 'before' in row and 'after' in row:
                action = {
                    "action": "edit_transcription",
                    "position": int(row['rel_x'] * settings['sound_duration']),
                    "before": row['before'],
                    "after": row['after'],
                }
            elif (match := BUBBLE_REGEX.match(row["action"])) and 'register_mouse_move' in row["action"]:
                action = {
                    "action": "move",
                    "method": "mouse",
                    "position": int(float(match.group(2)) * settings['sound_duration']),
                    "label": match.group(1),
                }
            elif (match := BUBBLE_REGEX.match(row["action"])) and 'register_shift_left_right' in row["action"]:
                action = {
                    "action": "move",
                    "method": "keyboard",
                    "position": int(float(match.group(2)) * settings['sound_duration']),
                    "label": match.group(1),
                }
            elif row["action"] == 'TranscriptionPanel.remove_all_annotations':
                action = {
                    "action": "remove_all",
                }
            elif row["action"] == 'TranscriptionPanel.remove_last_annotation':
                action = {
                    "action": "undo",
                    "label": rough_text_bubbles.pop() if rough_text_bubbles else None,
                    # TODO Not always accurate, eg after split on spaces.
                }
            elif (match := BUBBLE_REGEX.match(row["action"])) and 'contextMenuEvent' in row["action"]:
                action = {
                    "action": "delete",
                    "position": int(float(match.group(2)) * settings['sound_duration']),
                    "label": match.group(1),
                }
            elif row['action'] == 'ToneSwiperWindow.save':
                for filename, transcription in row["result"].items():
                    transcription = sorted([(int(a[0]), a[1]) for a in transcription], key=(lambda t: t[0]))
                    transcriptions.setdefault(filename, {}).setdefault(settings['transcriber'], {})[settings['transcribed']] = transcription
            if action is None:
                continue

            newrow = {"time": row["time"], **action, **settings}

            collected_data.append(newrow)

            # jsonencoder = DateTimeEncoder()
            # print(json.dumps(newrow, default=jsonencoder.default))

    df = pandas.DataFrame(collected_data)

    df = df.sort_values(['transcriber', 'session_n'])

    offsets = (
        df.groupby(['transcriber', 'session_n'])['time']
        .max()
        .groupby('transcriber')
        .cumsum()
        .groupby(['transcriber'])
        .shift(fill_value=pandas.Timedelta(0))
    )

    df['transcription_time_cumulative'] = [row['time'] + offsets[row['transcriber']][row['session_n']] for n, row in df.iterrows()]

    df_for_offsets = df.loc[df['action'].isin(['add_transcription', 'move', 'edit_transcription'])]  # TODO simplify using sound_durations?
    offsets2 = (
        df_for_offsets.groupby(['transcriber', 'session_n'])['sound_duration']
        .max()
        .groupby('transcriber')
        .cumsum()
        .groupby(['transcriber'])
        .shift(fill_value=0)
    )


    df['position_cumulative'] = [row['position'] if pandas.isna(row['position']) else (row['position'] + offsets2[row['transcriber']][row['session_n']]) for n, row in df.iterrows()]
    df['audio_time_cumulative'] = pandas.to_timedelta(df['position_cumulative'], unit='milliseconds') / 2

    df = df.dropna(subset=['audio_time_cumulative', 'transcription_time_cumulative'])

    df['audio_time_cumulative'] = df.groupby('transcriber')['audio_time_cumulative'].cummax()

    df["trans_sec"] = df['transcription_time_cumulative'].dt.total_seconds()
    df["audio_sec"] = df['audio_time_cumulative'].dt.total_seconds()

    # df["transcription_rate"] = (
    #     df
    #     .groupby("transcriber", group_keys=False)
    #     .apply(lambda g: g["trans_sec"].diff() / g["audio_sec"].diff()).rolling(window=20, center=True, min_periods=1).mean()
    # )
    df = df.reset_index()
    return df, transcriptions, sound_durations


class DateTimeEncoder(json.JSONEncoder):
    def default(self, o, *args, **kwargs):
        if isinstance(o, datetime.datetime):
            return o.strftime(DATETIME_FORMAT)
        if isinstance(o, datetime.timedelta):
            return int(o.total_seconds() * 1000)
        return super(o, *args, **kwargs)


if __name__ == '__main__':
    main()
