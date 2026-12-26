# SPDX-License-Identifier: Apache-2.0
"""Construct repeatable Japanese speaker turns without microphone data (macOS)."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
rate = 16000


def voice(name, text, speed=170):
    path = root / (name+'.wav')
    subprocess.run(['say', '-v', 'Kyoko', '-r', str(speed), '-o', str(path), '--file-format=WAVE',
                    '--data-format=LEI16@16000', text], check=True)
    samples, sr = sf.read(path, dtype='float32')
    assert sr == rate and samples.ndim == 1
    nz = np.where(np.abs(samples) > .005)[0]
    return samples[nz[0]:nz[-1]+1]


def compose(name, turns, length):
    audio = np.zeros(round(length*rate),dtype='float32')
    marks = []
    for start, samples in turns:
        i = round(rate*start)
        audio[i:i+len(samples)] += samples
        marks.append(dict(start=start,end=(i+len(samples))/rate))
    sf.write(root / (name+'.wav'), audio, rate)
    print(name,marks)
    (root / (name+'.json')).write_text(json.dumps(marks,indent=2))


simple = voice('question','こんにちは。日本の首都はどこですか？')
story = voice('request','浦島太郎の物語を、最初から詳しく話してください。')
stop = voice('redirect','あ、ちょっと待って。話を変えます。二たす三はいくつですか？',190)
long = voice('anecdote','あのね、きのうね、仕事が終わったあと、久しぶりに高校の友達と会ってきたんですよ。それでね、駅の近くにある小さなレストランに行ったんですけど、そこで食べたカレーがすごくおいしかったんです。それから、みんなで近くの公園を散歩したんですよ。',160)
compose('simple',[(.4,simple)],11)
compose('control',[(.4,story)],20)
compose('interrupt',[(.4,story),(9,stop)],20)
compose('listening',[(.4,long)],max(34,round(len(long)/rate)+7))
change = voice('new-question','ちょっと待ってください。その話はもう大丈夫です。日本の首都はどこですか？')
compose('change',[(.4,story),(7.36,change)],20)
halt = voice('stop','あ、もう大丈夫です。ここまででいいです。ありがとうございました。')
compose('halt',[(.4,story),(7.36,halt)],20)
correct = voice('correction','あ、ごめんなさい。浦島太郎じゃなくて、桃太郎です。桃太郎のお話をお願いします。',180)
compose('correct',[(.4,story),(7.36,correct)],24)
