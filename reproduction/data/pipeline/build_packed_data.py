from typing import Dict, List
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
import os, re, json, random, hashlib, time
import pandas as pd
import numpy as np
import torch
from datasets import Dataset, load_from_disk, concatenate_datasets
from transformers import AutoTokenizer
LOCAL_DATA_DIR=None
SYSTEM_DEFAULT='You are a helpful assistant.'
OUT=None
CACHE=None
COUNTER=0

def _map_cached(ds,*args,**kw):
 global COUNTER
 COUNTER+=1
 kw['cache_file_name']=str(CACHE/f'stage{COUNTER:02d}.arrow')
 if 'remove_columns' in kw:
  kw['remove_columns']=[k for k in kw['remove_columns'] if k in ds.column_names]
 return ds.map(*args,**kw)

def add_partition(ex):
 text=''.join((m.get('content','') or '').strip() for m in ex['messages'])
 h=hashlib.sha256(text.encode()).digest()
 return {'validation':int.from_bytes(h[:8],'big')%1000 < 5}

def _speaker_strip(s: str) -> str:
    """去除角色扮演标记（如 'User:'）和多余的空行。"""
    t = re.sub('^\\s*(User|Assistant|Human)\\s*:\\s*', '', (s or '').strip(), flags=re.IGNORECASE)
    t = re.sub('[ \\t]+\\n', '\n', t)
    t = re.sub('\\n{3,}', '\n\n', t)
    return t

def _clean_dialog(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """清理对话，防止 assistant 的回答中泄露了 'User:' 标记。"""
    _LEAKY_USER = re.compile('(^|\\n)\\s*(User|Human)\\s*:\\s*', re.IGNORECASE)
    cleaned = []
    for m in messages:
        txt = _speaker_strip(m['content'])
        if m['role'] == 'assistant':
            leak = _LEAKY_USER.search(txt)
            if leak:
                cut = txt[:leak.start()].strip()
                if len(cut) < 10:
                    return []
                txt = cut
        cleaned.append({'role': m['role'], 'content': txt})
    return cleaned

def _norm_to_messages_from_conversations(ex: Dict, field: str, system_text: str=SYSTEM_DEFAULT) -> Dict:
    """通用格式规范化。"""
    raw = ex.get(field, [])
    if not isinstance(raw, list):
        return {'messages': []}
    tmp = []
    for turn in raw:
        if not isinstance(turn, dict):
            continue
        role_raw = str(turn.get('role', turn.get('from', ''))).strip().lower()
        content = turn.get('content', turn.get('value', ''))
        if not isinstance(content, str) or not content.strip():
            continue
        if role_raw in ('human', 'user'):
            role = 'user'
        elif role_raw in ('gpt', 'assistant', 'bot'):
            role = 'assistant'
        elif role_raw == 'system':
            role = 'system'
        else:
            continue
        tmp.append({'role': role, 'content': content.strip()})
    if not tmp:
        return {'messages': []}
    sys_prefix_content = [m['content'] for m in tmp if m['role'] == 'system']
    full_system_prompt = (system_text + ('\n\n' + '\n\n'.join(sys_prefix_content) if sys_prefix_content else '')).strip()
    system_msg = {'role': 'system', 'content': full_system_prompt}
    rest = [m for m in tmp if m['role'] in ('user', 'assistant')]
    if not rest:
        return {'messages': []}
    cleaned = []
    for m in rest:
        if cleaned and cleaned[-1]['role'] == m['role']:
            cleaned[-1]['content'] += '\n\n' + m['content']
        else:
            cleaned.append(m)
    while cleaned and cleaned[0]['role'] != 'user':
        cleaned.pop(0)
    while cleaned and cleaned[-1]['role'] != 'assistant':
        cleaned.pop()
    if not cleaned or not any((m['role'] == 'assistant' and m['content'] for m in cleaned)):
        return {'messages': []}
    messages = [system_msg] + cleaned
    messages = _clean_dialog(messages)
    return {'messages': messages or []}

def group_texts(examples, block_size):
    features_to_pack = ['input_ids', 'attention_mask', 'labels']
    valid_columns = [k for k in features_to_pack if k in examples]
    concatenated_examples = {k: list(chain(*examples[k])) for k in valid_columns}
    total_length = len(concatenated_examples[valid_columns[0]])
    if total_length >= block_size:
        total_length = total_length // block_size * block_size
    result = {k: [t[i:i + block_size] for i in range(0, total_length, block_size)] for (k, t) in concatenated_examples.items()}
    return result

def build_encoder(tokenizer, block_size=2048):

    def tokenize_with_assistant_labels(messages: List[Dict[str, str]]):
        if len(messages) == 1 and messages[0]['role'] == 'text':
            text = messages[0]['content']
            text = tokenizer.bos_token + text + tokenizer.eos_token
            enc = tokenizer(text, truncation=True, max_length=block_size, padding=False, add_special_tokens=False)
            return {'input_ids': enc.input_ids, 'attention_mask': enc.attention_mask, 'labels': list(enc.input_ids)}
        try:
            full_input_ids = tokenizer.apply_chat_template(messages, tokenize=True, truncation=True, max_length=block_size, padding=False, add_generation_prompt=False)
        except Exception:
            return None
        if not full_input_ids:
            return None
        labels = [-100] * len(full_input_ids)
        for (i, msg) in enumerate(messages):
            if msg['role'] == 'assistant':
                prefix_messages = messages[:i]
                prefix_ids = tokenizer.apply_chat_template(prefix_messages, tokenize=True, truncation=False, padding=False, add_generation_prompt=True)
                current_messages = messages[:i + 1]
                current_ids = tokenizer.apply_chat_template(current_messages, tokenize=True, truncation=False, padding=False, add_generation_prompt=False)
                start_index = len(prefix_ids)
                end_index = len(current_ids)
                if start_index < len(full_input_ids):
                    valid_end = min(end_index, len(full_input_ids))
                    labels[start_index:valid_end] = full_input_ids[start_index:valid_end]
        if all((L == -100 for L in labels)):
            return None
        return {'input_ids': full_input_ids, 'attention_mask': [1] * len(full_input_ids), 'labels': labels}

    def preprocess_batch(examples: Dict[str, List]):
        batch_output = {'input_ids': [], 'attention_mask': [], 'labels': []}
        for msgs in examples['messages']:
            if not msgs:
                continue
            item = tokenize_with_assistant_labels(msgs)
            if item:
                batch_output['input_ids'].append(item['input_ids'])
                batch_output['attention_mask'].append(item['attention_mask'])
                batch_output['labels'].append(item['labels'])
        return batch_output
    return preprocess_batch

@dataclass
class DataCollatorForCausalLMWithLabels:
    tokenizer: AutoTokenizer
    pad_to_multiple_of: int = 8

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max((len(f['input_ids']) for f in features))
        if self.pad_to_multiple_of > 0:
            max_len = int(np.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of)

        def pad(seq: List[int], pad_id: int) -> List[int]:
            return seq + [pad_id] * (max_len - len(seq))
        batch = {}
        batch['input_ids'] = torch.tensor([pad(f['input_ids'], self.tokenizer.pad_token_id) for f in features], dtype=torch.long)
        batch['attention_mask'] = torch.tensor([pad(f['attention_mask'], 0) for f in features], dtype=torch.long)
        batch['labels'] = torch.tensor([pad(f['labels'], -100) for f in features], dtype=torch.long)
        return batch

def _get_text_from_messages(messages: List[Dict[str, str]]) -> str:
    return ''.join(((m.get('content', '') or '').strip() for m in messages))

def prepare_chat_datasets(repo_id: str, block_size: int=2048, num_proc: int=8, min_token_len: int=100):
    print(f"Loading tokenizer for '{repo_id}'...")
    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False, local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    llama2_template = "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\n' + system_message + '\n<</SYS>>\n\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}"
    if tokenizer.chat_template is None or 'INST' not in str(tokenizer.chat_template):
        print('Applying explicit Llama 2 chat template...')
        tokenizer.chat_template = llama2_template

    def _norm_gsm8k(ex):
        return {'messages': [{'role': 'system', 'content': 'You are a math expert. Solve step-by-step.'}, {'role': 'user', 'content': ex['question']}, {'role': 'assistant', 'content': ex['answer']}]}

    def _norm_metamath(ex):
        return {'messages': [{'role': 'user', 'content': ex['query']}, {'role': 'assistant', 'content': ex['response']}]}

    def _norm_orca(ex):
        msgs = []
        for turn in ex['conversations']:
            role = 'user' if turn['from'] == 'human' else 'assistant'
            if turn['from'] == 'system':
                role = 'system'
            msgs.append({'role': role, 'content': turn['value']})
        return {'messages': msgs}

    def _norm_code(ex):
        prompt = f"{ex['instruction']}\n{ex['input']}" if ex['input'] else ex['instruction']
        return {'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': f"```python\n{ex['output']}\n```"}]}

    def _norm_summarization(ex):
        return {'messages': [{'role': 'system', 'content': 'Summarize the following text concisely.'}, {'role': 'user', 'content': ex['document']}, {'role': 'assistant', 'content': ex['summary']}]}

    def generate_arithmetic_data(num_samples=100000):
        print(f'Generating {num_samples} GSM8K-aligned arithmetic drills...')
        data = []
        for _ in range(num_samples):
            op_type = random.choices(['add_sub', 'mul', 'div', 'money'], weights=[40, 30, 20, 10], k=1)[0]
            q_str = ''
            a_str = ''
            if op_type == 'add_sub':
                a = random.randint(1, 500)
                b = random.randint(1, 500)
                if random.random() > 0.5:
                    res = a + b
                    expression = f'{a} + {b}'
                else:
                    high = max(a, b)
                    low = min(a, b)
                    res = high - low
                    expression = f'{high} - {low}'
            elif op_type == 'mul':
                subtype = random.choice(['table', 'tens', 'simple'])
                if subtype == 'table':
                    (a, b) = (random.randint(1, 12), random.randint(1, 12))
                elif subtype == 'tens':
                    a = random.randint(1, 9) * 10
                    b = random.randint(1, 20)
                else:
                    a = random.randint(10, 50)
                    b = random.randint(2, 9)
                res = a * b
                expression = f'{a} * {b}'
            elif op_type == 'div':
                b = random.randint(2, 20)
                ans = random.randint(2, 50)
                a = b * ans
                res = ans
                expression = f'{a} / {b}'
            elif op_type == 'money':
                a = random.randint(1, 100)
                b = random.randint(1, 100)
                res = a + b
                expression = f'${a} + ${b}'
                calc_exp = f'{a}+{b}'
            if op_type == 'money':
                q_str = f'Calculate: {expression} ='
                a_str = f'{expression} = <<{calc_exp}={res}>>${res}'
            else:
                q_str = f'Calculate: {expression} ='
                a_str = f'{expression} = <<{expression}={res}>>{res}'
            data.append({'messages': [{'role': 'user', 'content': q_str}, {'role': 'assistant', 'content': a_str}]})
        return Dataset.from_pandas(pd.DataFrame(data))
    datasets_pool = {}
    print('Loading General Chat...')
    try:
        ds_hermes = _map_cached(load_from_disk(f'{LOCAL_DATA_DIR}/openhermes_2_5'), lambda ex: _norm_to_messages_from_conversations(ex, 'conversations'), num_proc=num_proc, remove_columns=['conversations', 'source', 'category', 'custom_instruction', 'hash', 'avatarUrl', 'model_name', 'title', 'topic', 'language', 'id', 'views', 'idx'])
        ds_ultra = _map_cached(load_from_disk(f'{LOCAL_DATA_DIR}/ultrachat_200k'), lambda ex: _norm_to_messages_from_conversations(ex, 'messages'), num_proc=num_proc, remove_columns=['prompt', 'prompt_id', 'messages'])

        def safe_select_cols(ds):
            return ds.select_columns(['messages'])
        datasets_pool['general'] = concatenate_datasets([safe_select_cols(ds_hermes), safe_select_cols(ds_ultra)])
    except Exception as e:
        raise RuntimeError('Required source failed: General load error:') from e
    print('Loading Math...')
    try:
        ds_gsm = _map_cached(load_from_disk(f'{LOCAL_DATA_DIR}/eval_gsm8k_train'), _norm_gsm8k, num_proc=num_proc, remove_columns=['question', 'answer'])
        ds_meta = _map_cached(load_from_disk(f'{LOCAL_DATA_DIR}/MetaMathQA'), _norm_metamath, num_proc=num_proc, remove_columns=['query', 'response', 'type'])
        ds_arith = Dataset.from_pandas(pd.DataFrame(generate_arithmetic_data(80000)))
        datasets_pool['math'] = concatenate_datasets([ds_gsm, ds_meta, ds_arith])
    except Exception as e:
        raise RuntimeError('Required source failed: Math load error:') from e
    print('Loading Context & Reasoning...')
    ctx_list = []
    try:
        print('  -> Loading SlimOrca...')
        ds_orca_raw = load_from_disk(f'{LOCAL_DATA_DIR}/SlimOrca')
        cols_to_remove = ds_orca_raw.column_names
        ds_orca = _map_cached(ds_orca_raw, _norm_orca, num_proc=num_proc, remove_columns=cols_to_remove)
        ctx_list.append(ds_orca)
    except Exception as e:
        raise RuntimeError('Required source failed: [Error] SlimOrca load failed:') from e
    try:
        if os.path.exists(f'{LOCAL_DATA_DIR}/xsum'):
            print('  -> Loading XSum...')
            ds_xsum_raw = load_from_disk(f'{LOCAL_DATA_DIR}/xsum')
            if hasattr(ds_xsum_raw, 'keys') and 'train' in ds_xsum_raw:
                ds_xsum_raw = ds_xsum_raw['train']
            ds_xsum = _map_cached(ds_xsum_raw, _norm_summarization, num_proc=num_proc, remove_columns=ds_xsum_raw.column_names)
            ctx_list.append(ds_xsum)
    except Exception as e:
        raise RuntimeError('Required source failed: [Error] XSum load failed:') from e
    try:
        if os.path.exists(f'{LOCAL_DATA_DIR}/gigaword'):
            print('  -> Loading Gigaword...')
            ds_giga_raw = load_from_disk(f'{LOCAL_DATA_DIR}/gigaword')
            if hasattr(ds_giga_raw, 'keys') and 'train' in ds_giga_raw:
                ds_giga_raw = ds_giga_raw['train']
            ds_giga_raw = ds_giga_raw.select(range(100000))
            ds_giga = _map_cached(ds_giga_raw, _norm_summarization, num_proc=num_proc, remove_columns=ds_giga_raw.column_names)
            ctx_list.append(ds_giga)
    except Exception as e:
        raise RuntimeError('Required source failed: [Error] Gigaword load failed:') from e
    if len(ctx_list) > 0:
        datasets_pool['context'] = concatenate_datasets(ctx_list)
        print(f"Context Pool Size: {len(datasets_pool['context'])}")
    else:
        raise ValueError('CRITICAL: No Context/Reasoning datasets loaded! Check paths.')
    TOTAL_SAMPLES = 3000000
    print('>>> Mixing Strategy: 40% General | 40% Math | 20% Context')
    n_gen = int(TOTAL_SAMPLES * 0.4)
    ds_gen_final = datasets_pool['general'].shuffle(seed=42)
    if len(ds_gen_final) < n_gen:
        ds_gen_final = concatenate_datasets([ds_gen_final] * (n_gen // len(ds_gen_final) + 1))
    ds_gen_final = ds_gen_final.select(range(n_gen))
    n_math = int(TOTAL_SAMPLES * 0.4)
    ds_math_final = datasets_pool['math'].shuffle(seed=42)
    if len(ds_math_final) < n_math:
        ds_math_final = concatenate_datasets([ds_math_final] * (n_math // len(ds_math_final) + 1))
    ds_math_final = ds_math_final.select(range(n_math))
    n_ctx = int(TOTAL_SAMPLES * 0.2)
    ds_ctx_final = datasets_pool['context'].shuffle(seed=42)
    if len(ds_ctx_final) < n_ctx:
        ds_ctx_final = concatenate_datasets([ds_ctx_final] * (n_ctx // len(ds_ctx_final) + 1))
    ds_ctx_final = ds_ctx_final.select(range(n_ctx))
    mixed_ds = concatenate_datasets([ds_gen_final, ds_math_final, ds_ctx_final]).shuffle(seed=42)
    print(f'Final Dataset Size: {len(mixed_ds)}')
    assert set(datasets_pool) == {'general', 'math', 'context'}
    mixed_ds = _map_cached(mixed_ds, add_partition, num_proc=num_proc)
    train_raw = mixed_ds.filter(lambda x: not x['validation'], num_proc=num_proc, cache_file_name=str(CACHE / 'partition_train.arrow'))
    val_raw = mixed_ds.filter(lambda x: x['validation'], num_proc=num_proc, cache_file_name=str(CACHE / 'partition_val.arrow'))
    encode_fn = build_encoder(tokenizer, block_size=block_size)
    output = {}
    for (split_name, raw) in [('val', val_raw), ('train', train_raw)]:
        tokenized = _map_cached(raw, encode_fn, batched=True, batch_size=1000, remove_columns=raw.column_names, num_proc=num_proc)
        packed = _map_cached(tokenized, lambda x: group_texts(x, block_size=block_size), batched=True, batch_size=1000, num_proc=num_proc)
        packed = packed.filter(lambda x: len(x['input_ids']) == block_size and any((y != -100 for y in x['labels'][1:])), num_proc=num_proc, cache_file_name=str(CACHE / (split_name + '_valid.arrow')))
        packed.save_to_disk(str(OUT / split_name), max_shard_size='1GB')
        output[split_name] = len(packed)
        print('SAVED', split_name, len(packed), flush=True)
    tokenizer.save_pretrained(OUT / 'tokenizer')
    return output


def file_sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda: stream.read(8*1024**2),b''):h.update(chunk)
 return h.hexdigest()

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description='Build one shared HF-derived recovery dataset for all four NB values.')
 parser.add_argument('--paths',type=Path,required=True)
 parser.add_argument('--num-proc',type=int,default=12)
 args=parser.parse_args()
 paths=json.loads(args.paths.read_text())
 assert all('REPLACE' not in paths[k] for k in ['raw_data','packed_data','base_model','hf_root'])
 LOCAL_DATA_DIR=str(Path(paths['raw_data']).expanduser().resolve())
 OUT=Path(paths['packed_data']).expanduser().resolve();CACHE=OUT/'build_cache'
 hf_root=Path(paths['hf_root']).expanduser().resolve()
 model_root=Path(paths['base_model']).expanduser().resolve()
 assert model_root==hf_root/'base_model'
 downloaded=json.loads((hf_root/'download_manifest.json').read_text())
 assert downloaded['sources']['base_model']['passed']
 for asset in downloaded['sources']['base_model']['files']:
  assert file_sha(hf_root/asset['path'])==asset['sha256'],asset['path']
 source_manifest=Path(LOCAL_DATA_DIR)/'prepared_manifest.json'
 prepared=json.loads(source_manifest.read_text());assert prepared['passed']
 assert prepared['source_lock_sha256']==downloaded['hf_sources_lock_sha256']
 for name in ['openhermes_2_5','ultrachat_200k','eval_gsm8k_train','MetaMathQA','SlimOrca','xsum','gigaword']:
  directory=Path(LOCAL_DATA_DIR)/name
  identity=json.loads((directory/'_hf_prepared.json').read_text())
  for asset in identity['files']:assert file_sha(directory/asset['path'])==asset['sha256'],(name,asset['path'])
 if OUT.exists():raise RuntimeError('Use a fresh packed_data directory; do not mix partial builds')
 OUT.mkdir(parents=True);CACHE.mkdir()
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(1)
 started=time.time()
 result=prepare_chat_datasets(str(Path(paths['base_model']).expanduser().resolve()),num_proc=args.num_proc)
 manifest=dict(**result,version='hf_ce_v2',seed=42,block_size=2048,requested_samples=3000000,
  mixture_by_sample={'general':.4,'math':.4,'context':.2},num_proc=args.num_proc,map_batch_size=1000,
  source_lock_sha256=prepared['source_lock_sha256'],prepared_manifest_sha256=file_sha(source_manifest),
  builder_sha256=file_sha(__file__),
  sampling='category pools concatenate, seed42 shuffle, explicit repetition to quota',
  val_split='SHA256(normalized message content), first64bits modulo1000 <5 before packing',
  identity='New pinned HF reconstruction, shared by NB16/17/18/19; not historical byte identity',
  started_at=started,finished_at=time.time())
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 files=[]
 for f in sorted(OUT.rglob('*')):
  if f.is_file() and 'build_cache' not in f.relative_to(OUT).parts:
   files.append(dict(path=f.relative_to(OUT).as_posix(),bytes=f.stat().st_size,sha256=file_sha(f)))
 checks={}
 for split in ['train','val']:
  ds=load_from_disk(str(OUT/split));assert len(ds)>0
  supervised=0
  for row in ds.select(range(min(1024,len(ds)))):
   assert all(len(row[k])==2048 for k in ['input_ids','attention_mask','labels'])
   valid=sum(v!=-100 for v in row['labels'][1:]);assert valid>0;supervised+=valid
  checks[split]=dict(blocks=len(ds),checked_blocks=min(1024,len(ds)),sampled_supervised_tokens=supervised)
 audit=dict(passed=True,data_manifest_sha256=file_sha(OUT/'manifest.json'),files=files,checks=checks)
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(json.dumps(manifest),flush=True)
