import json
import torch
import transformers  
import os
import random
from tqdm import tqdm
import argparse
import time

from data_process import *
from utils import *

def main(pathfile, candfile, args):
    data_record = Data_record(args, pathfile, candfile)

    from vllm import LLM, SamplingParams

    llm_path = "LLMs/Qwen2.5-7B-Instruct"
    pipeline = LLM(model=llm_path) 
    tokenizer = transformers.AutoTokenizer.from_pretrained(llm_path)
    sampling_params = SamplingParams(temperature=args.llm_temp, top_p=0.9, max_tokens=1024)

    time_point = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

    os.makedirs(f'record/executor_{args.st}_{time_point}')
    outfile_path = f'record/executor_{args.st}_{time_point}/out_things_record.json'
    results_file_path = f'record/executor_{args.st}_{time_point}/results_record.json'
    out_file = {j:{} for j in range(data_record.lenq)}
    result_file = {}

    ### allocate tasks to agents with different expertise ###
    agent_role = ['pharmacist', 'pharmacokineticist', 'pharmacologist']
    agent_role_num = 3

    round_count = 0

    conclusion = ["" for j in range(data_record.lenq)]
    stop_flag = [0 for j in range(data_record.lenq)]
    for round_count in range(args.debate_round):
        if round_count > 0:
            agent_role_split, agent_role_intro = split_role_2(args, data_record, pipeline, tokenizer, sampling_params, agent_role_num, conclusion)

        ragsrc = {}
        agent_role_round = [f'{j}_round{round_count}' for j in agent_role]
        for j in range(agent_role_num):
            if round_count == 0:
                ragsrc[agent_role[j]] = rag_selection(args, data_record, pipeline, tokenizer, sampling_params, agent_role[j], conclusion)
            else:
                agr = [agent_role_split[k][j] for k in range(data_record.lenq)]
                agt = [agent_role_intro[k][j] for k in range(data_record.lenq)]
                ragsrc[agent_role[j]] = rag_selection_2(args, data_record, pipeline, tokenizer, sampling_params, agr, conclusion, agt)
            id_map, prompt_count = [], 0
            prompt_this = []
            for k in range(data_record.lenq):
                if stop_flag[k] == 0:
                    id_map.append(prompt_count)
                    prompt_count += 1
                    entry_id = str(k)
                    if round_count == 0:
                        des_init = agent1_prompts(args, agent_role[j], round_count)
                    else:
                        des_init = agent2_prompts(args, agent_role_split[k][j], round_count, agent_role_intro[k][j])
                    q = obtain_agent1(args, data_record.questions[entry_id], ragsrc[agent_role[j]][k], conclusion[k])
                    messages = [{"role": "system", "content": des_init}, {"role": "user", "content":  q}]
                    prompt_processed = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    prompt_this.append(prompt_processed)
                else:
                    id_map.append(-1)
            
            output = pipeline.generate(prompt_this, sampling_params)

            for k in range(data_record.lenq):
                if stop_flag[k] == 0:
                    question = prompt_this[id_map[k]]
                    answer = output[id_map[k]].outputs[0].text
                    out_file_this = {
                        'id': k,
                        'triplets': data_record.questions[str(k)]['code'], 
                        'text_problem': data_record.questions[str(k)]['drugs'], 
                        'rag_content': ragsrc[agent_role[j]][k],
                        'question': question,
                        'answer': answer
                    }
                    out_file[k][f'{agent_role[j]}_round{round_count}'] = out_file_this
                else:
                    out_file[k][f'{agent_role[j]}_round{round_count}'] = out_file[k][f'{agent_role[j]}_round{round_count - 1}']
                    out_file[k][f'{agent_role[j]}_round{round_count}']['already_stop'] = 1

        stop_flag, conclusion = conclusion_agent(args, agent_role_round, out_file, data_record, result_file, round_count, [pipeline, tokenizer, sampling_params], stop_flag)

    result_file['args'] = vars(args)
    with open(outfile_path, 'w') as file:
        json.dump(out_file, file, indent=4)

    with open(results_file_path, 'w') as file:
        json.dump(result_file, file, indent=4)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Parser for DDIAgent executor")
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--st', type=str, default='S2', help='DDI prediction setting')
    parser.add_argument('--cand_prob', type=int, default=1, help='whether to add DDI candidate probability?') 

    parser.add_argument('--ddi_des', type=int, default=1, help='Whether add description of ddis.')

    parser.add_argument('--RAG', type=int, default = 1, help='Whether add one similar triplet for rag.')
    parser.add_argument('--RAG_des', type=int, default = 0, help='Whether add drug description in RAG part.')
    parser.add_argument('--RAG_type_num', type=int, default = 5, help='Number of relevant DDI for each candidate class.')
    parser.add_argument('--RAG_all', type=int, default = 0, help='Whether to conduct RAG for all circles.')
    parser.add_argument('--candi', type=int, default = 5, help='Candidate DDI types?.')

    parser.add_argument('--seed', type=int, default=1111, help='random seed')

    ### parameter to control collaboration strategy
    parser.add_argument('--debate_round', type=int, default=4, help='additional round for iteration')
    parser.add_argument('--conclusion_agent', type=int, default=0, help='whether use a conclusion agent rather than majority voting')

    ### parameter for LLMs
    parser.add_argument('--llm_temp', type=float, default=0.9, help='llm temperature')

    args = parser.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    random.seed(args.seed)

    pathfile = f'data/drugbank/real/path/hop2_test_{args.st}.json'

    candfile=f'data/drugbank/real/DB_{args.st}test_pred.json'

    args.prob = 1

    main(pathfile, candfile, args=args)

