"""Generic experimental QPS/CTC helper; no case IDs, downloads, or timing overrides."""
from pathlib import Path
import sys,re

import numpy as np
from quran_transcript import quran_phonetizer,MoshafAttributes

# Display/pause/sajdah/hizb annotations and RTL formatting only. Small seen
# (U+06DC) and the tanween determiner (U+06ED) affect the pinned compiler.
ANNOTATIONS=re.compile('[\u06d6-\u06db\u06dd-\u06de\u06e9\u200f]')

def canonical_phone_target(words,attributes,vocabulary,*,pause_before=(),right_context_words=0):
    """words=[{text, wordId,...}]; preserve IDs. Real stops must be explicit hypotheses.

    right_context_words remain in connected pronunciation context but are excluded
    from the returned CTC target. No supplied canonical consonants/vowels change.
    Phone ownership can overlap under contextual rules; callers must inspect it.
    """
    if not words or not 0<=right_context_words<len(words):raise ValueError('Invalid word/context count')
    cleaned=[ANNOTATIONS.sub('',w['text']).strip()for w in words]
    normalization_trace=[{'wordIndex':i,'removedCharacters':[{
        'offset':m.start(),'character':m.group(),'codepoint':f'U+{ord(m.group()):04X}'}
        for m in ANNOTATIONS.finditer(w['text'])]}for i,w in enumerate(words)]
    breaks=sorted({0,len(words),*pause_before})
    if any(i<0 or i>len(words)for i in breaks):raise ValueError('Pause index outside words')
    phones='';owners=[];normalizations=[]
    for a,b in zip(breaks,breaks[1:]):
        text=' '.join(cleaned[a:b]);out=quran_phonetizer(text,MoshafAttributes(**attributes),remove_spaces=True)
        if len(out.mappings)!=len(text):raise ValueError('QPS mapping length mismatch')
        chunkowners=[set()for _ in out.phonemes];pos=0
        for i in range(a,b):
            for mp in out.mappings[pos:pos+len(cleaned[i])]:
                if not mp.deleted:
                    for j in range(*mp.pos):chunkowners[j].add(i)
            pos+=len(cleaned[i])+1
        phones+=out.phonemes;owners+=chunkowners
    limit=len(words)-right_context_words
    selected=[j for j,o in enumerate(owners)if o and min(o)<limit]
    if not selected:raise ValueError('No target phones')
    upto=max(selected)+1;phones=phones[:upto];owners=owners[:upto]
    if any(not x for x in owners):raise ValueError('Unowned target phone')
    if any(ch not in vocabulary for ch in phones):raise ValueError('OOV target phone')
    return {'phones':phones,'tokenIds':[vocabulary[ch]for ch in phones],
        'phoneOwnerIndices':[sorted(x)for x in owners],
        'words':[{**w,'normalizedText':cleaned[i]}for i,w in enumerate(words[:limit])],
        'overlappingPhoneIndices':[j for j,o in enumerate(owners)if len(o)>1],
        'attributes':attributes,'pauseBefore':list(pause_before),'rightContextWords':right_context_words,
        'annotationNormalization':'Display-only v2: remove U+06D6–U+06DB, U+06DD–U+06DE, U+06E9 and U+200F; preserve pronunciation annotations and original text.',
        'annotationNormalizationVersion':2,'annotationNormalizationTrace':normalization_trace}

def align(logp,labels):
    ext=np.zeros(2*len(labels)+1,np.int32);ext[1::2]=labels;S=len(ext);T=len(logp)
    dp=np.full((T,S),-np.inf);back=np.zeros((T,S),np.int8)
    dp[0,0]=0;dp[0,1]=logp[0,ext[1]]
    for t in range(1,T):
        stay=dp[t-1];one=np.r_[-np.inf,stay[:-1]];two=np.r_[-np.inf,-np.inf,stay[:-2]]
        permit=(ext!=0)&(ext!=np.r_[0,0,ext[:-2]])
        two[~permit]=-np.inf;choices=np.stack([stay,one,two]);which=choices.argmax(axis=0)
        dp[t]=choices[which,np.arange(S)]+logp[t,ext];back[t]=which
        dp[t,0]=0 # free leading context, including preceding word tail
    # Free trailing context; target words themselves must all be emitted in order.
    end=int(np.argmax(dp[:,S-2]));score=float(dp[end,S-2]);s=S-2;path=[]
    if not np.isfinite(score):raise ValueError('No complete canonical CTC path')
    for t in range(end,-1,-1):
        if s%2:path.append((t,s//2))
        s-=int(back[t,s])
        if s==0:break
    return sorted(path),score


def align_owned_probabilities(probabilities,target,*,audio_start=0.,frame_step=.04):
    """Return model-grid evidence; a forced path is not proof of an acoustic onset."""
    if probabilities.ndim!=2 or not np.isfinite(probabilities).all():raise ValueError('Invalid probability array')
    path,score=align(np.log(np.maximum(probabilities,1e-30)),target['tokenIds'])
    tokens=[]
    for j,(phone,token_id)in enumerate(zip(target['phones'],target['tokenIds'])):
        frames=[t for t,i in path if i==j]
        if not frames:raise ValueError('Incomplete forced phone path')
        p=probabilities[frames,token_id]
        tokens.append({'phone':phone,'index':j,'ownerIndices':target['phoneOwnerIndices'][j],
            'firstFrame':min(frames),'lastFrame':max(frames),'start':audio_start+min(frames)*frame_step,
            'end':audio_start+(max(frames)+1)*frame_step,'maxProbability':float(p.max())})
    words=[]
    for i,word in enumerate(target['words']):
        own=[t for t in tokens if i in t['ownerIndices']]
        if not own:raise ValueError('Canonical word has no owned phones')
        words.append({**word,'start':own[0]['start'],'lastPhoneEnd':own[-1]['end'],
            'firstPhoneProbabilities':[t['maxProbability']for t in own[:4]],
            'minimumPhoneProbability':min(t['maxProbability']for t in own),
            'hasSharedPhone':any(len(t['ownerIndices'])>1 for t in own)})
    return {'words':words,'phones':tokens,'pathScore':score,'frameStep':frame_step,
        'warning':'Uncalibrated CTC frame positions. Forced weak phones and blank spans are not acoustic boundary approval.'}

def load_local_phoneme_model(model_directory,*,allocator_bytes=6_000_000_000):
    import json,torch
    from transformers import SeamlessM4TFeatureExtractor
    from .configuration_multi_level_ctc import Wav2Vec2BertForMultilevelCTCConfig
    from .modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback disabled')
    torch.cuda.set_per_process_memory_fraction(min(1.,allocator_bytes/torch.cuda.get_device_properties(0).total_memory))
    directory=Path(model_directory)
    config=Wav2Vec2BertForMultilevelCTCConfig(**json.loads((directory/'config.json').read_text()));config._attn_implementation='eager'
    model=Wav2Vec2BertForMultilevelCTC.from_pretrained(str(directory),config=config,local_files_only=True,use_safetensors=True,torch_dtype=torch.bfloat16).eval().to('cuda')
    processor=SeamlessM4TFeatureExtractor(**json.loads((directory/'preprocessor_config.json').read_text()))
    vocabulary=json.loads((directory/'vocab.json').read_text())['phonemes']
    step=.01*processor.stride*(config.adapter_stride**config.num_adapter_layers if config.add_adapter else 1)
    return model,processor,vocabulary,step

def phoneme_probabilities(audio,model,processor,*,sample_rate=16000):
    import torch
    if sample_rate!=16000:raise ValueError('Expected16kHz mono input')
    features=processor(np.asarray(audio,dtype=np.float32),sampling_rate=sample_rate,return_tensors='pt')
    features={k:v.to('cuda',dtype=torch.bfloat16 if v.is_floating_point()else v.dtype)for k,v in features.items()}
    with torch.inference_mode():return model(**features).logits['phonemes'][0].float().softmax(-1).cpu().numpy()
