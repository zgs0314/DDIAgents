import json
from jinja2 import Template
from sklearn.metrics import f1_score, cohen_kappa_score, accuracy_score
import re
import numpy as np
from collections import Counter

with open("data/drugbank/real/DB_DDI_rel.json", 'r') as f:
    DDI_dicttt = json.load(f)
DDI_cont2id = {DDI_dicttt[j]['name']: int(j) for j in DDI_dicttt}

### for agent 1

DDI_type_dict = {
    "A": [2, 12, 17, 61, 66], ### Absorption interactions
    "B": [42, 44, 72, 74], ### Distribution interactions
    "C": [3, 10, 46], ### Metabolic interactions
    "D": [64, 71], ### Excretion interactions
    "E": [0, 1, 5, 6, 7, 8, 9, 14, 15, 18, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 43, 45, 51, 52, 53, 54, 55, 56, 58, 59, 62, 63, 67, 68, 70, 73, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85], ### Synergistic effects
    "F": [4, 11, 13, 16, 25, 28, 36, 47, 48, 49, 50, 57, 60, 65, 69, 75] ### Antagonistic effects
}

def jaccard_similarity(str1, str2):
    set1 = set(str1.split())
    set2 = set(str2.split())
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union    

def check_results(args, ans_file, role, data_record, reconcile = 0):
    total_questions = 0
    with open('data/drugbank/real/DB_DDI_rel.json', 'r') as f:
        relation_vocab = json.load(f)
        # 提取'name'字段，并将键转换为整数
        labmap = {v.get('name', 'Unknown'): int(k) for k, v in relation_vocab.items()}

    labels = []
    preds = []
    confidence = []

    if args.st == 'S1':
        with open('data/drugbank/real/DB_S1test_pred.json', 'r') as f:
            ana_result = json.load(f)
    elif args.st == 'S2':
        with open('data/drugbank/real/DB_S2test_pred.json', 'r') as f:
            ana_result = json.load(f)

    wrong = 0
    
    for j in range(data_record.lenq):

        if reconcile == 0:
            answer_str = ans_file[j][role]['answer']
        else:
            try:
                answer_str = re.search(r'\b([A-E])\.?\b', ans_file[j][role]['answer'].split("Answer")[1].split("Confidence")[0]).group()
            except:
                answer_str = 'A'
                wrong += 1
            try: 
                confidence_num = float(re.search(r'\d+\.\d+', ans_file[j][role]['answer'].split("Confidence")[1].split("Reasoning")[0]).group())
            except:
                confidence_num = 0.5
                wrong += 1

        drug1, drug2, template_string, r_id = ans_file[j][role]['text_problem']
        gold_answer = template_string
        gold_answer = gold_answer[:-1]  # delete .
        labels.append(labmap[template_string])

        # Extract option letter from answer (A, B, C, D, E)
        option_match = re.search(r'\b([A-E])\.?\b', answer_str)
        if option_match:
            option_letter = option_match.group(1)
            option_index = ord(option_letter) - ord('A')  # Convert A->0, B->1, C->2, etc.
            
            # Get the corresponding prediction from the top 5 candidates
            if option_index < len(ana_result[total_questions]['predictions'][:args.candi]):
                pred = ana_result[total_questions]['predictions'][option_index]['relation_id']
            else:
                pred = 0  # Default if option is out of range.lenq
        else:
            sim = 0
            pred = 0
            if 'nteraction type: ' in answer_str:
                ast = answer_str.split('nteraction type: ')[1]
                for k in ana_result[total_questions]['predictions'][:args.candi]:
                    sim_ = jaccard_similarity(relation_vocab[str(k['relation_id'])]['name'], ast)
                    if sim_ > sim:
                        sim = sim_
                        pred = k['relation_id']

        preds.append(pred)
        if reconcile:
            confidence.append(confidence_num)
        total_questions += 1
    
    print(f"Wrong frequence: {wrong}.")

    # Calculate and print metrics
    if total_questions > 0:
        acc_abc =  accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        kappa_score = cohen_kappa_score(labels, preds)
        out_str = f" ACC: {acc_abc:.4f} F1: {f1:.4f} Kappa: {kappa_score:.4f}"
        print(out_str)
    else:
        print("No valid questions processed.")
        out_str = ' '

    print('total question:', total_questions)

    if reconcile:
        return preds, labels, out_str, confidence
    else:
        return preds, labels, out_str


def split_role_2(args, data_record, pipeline, tokenizer, sampling_params, agent_role_num, conclusion):
    agent_role_split, agent_role_intro = [], []
    prompt_this = []
    des_init = "You are a medical expert who specializes in categorizing a specific drug-drug interaction prediction problem into specific areas of medicine.\n"
    des_init += "You need to complete the following steps:\n"
    des_init += "1. Carefully read the drug-drug interaction prediction problem with candidate choices and feed backs from last iteration round.\n"
    des_init += "2. Based on the problem, provide three different experts that are suitable to answer the question from different perspectives.\n"
    des_init += f"3. Provide three expert names and use one sentence to describe their roles, respectively. They should not be pharmacist, pharmacokineticist, or pharmacologist. You should output in exactly the same format as '''(1) [expert1 name]: [one sentence describes the role of expert1].\n (2) [expert2 name]: [one sentence describes the role of expert2]. \n (3) [expert3 name]: [one sentence describes the role of expert3].'''."
    for k in range(data_record.lenq):
        entry_id = str(k)
        dtr_this = data_record.questions[entry_id]
        q = 'Question:' + dtr_this['question'] + '\n'
        q += dtr_this['drug_des'][0] + '\n' + dtr_this['drug_des'][1]+ '\n'
        q += 'Candidate interaction types:'
        for l in range(args.candi):
            q += dtr_this['options'][l] + '\n'
        q += 'Analysis in the last round:' + conclusion[k]
        q += '\n\n Please provide your split of three experts: '
        
        messages = [{"role": "system", "content": des_init}, {"role": "user", "content":  q},]

        prompt_processed = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_this.append(prompt_processed)

    output = pipeline.generate(prompt_this, sampling_params)

    if agent_role_num == 3:
        for k in range(data_record.lenq):
            answer = output[k].outputs[0].text
            # expert0 = 
            try:
                expert0 = answer.split('(1)')[1].split('(2)')[0].split(':')
                expert1 = answer.split('(2)')[1].split('(3)')[0].split(':')
                expert2 = answer.split('(3)')[1].split(':')
                agent_role_split.append([expert0[0], expert1[0], expert2[0]])
                agent_role_intro.append([expert0[1], expert1[1], expert2[1]])
            except:
                agent_role_split.append(['pharmacist', 'pharmacokineticist', 'pharmacologist'])
                agent_role_intro.append([
                    "Evaluates clinical relevance and potential risks of drug-drug interactions based on therapeutic use and patient safety.", 
                    "Analyzes how co-administered drugs influence each other's absorption, distribution, metabolism, and excretion.", 
                    "Investigates molecular and mechanistic bases of drug-drug interactions, focusing on receptor activity and biochemical pathways."
                ])
    return agent_role_split, agent_role_intro


### function for agent1 scheme, including rag content selection, question organization and conclusion module
def rag_selection(args, data_record, pipeline, tokenizer, sampling_params, agent_role, conclusion):
    rag_selection_list = []
    prompt_this = []
    if agent_role == 'pharmacist':
        des_init = "You are a pharmacist emphasizing practical, patient-oriented risks and outcomes. "
    elif agent_role == 'pharmacokineticist':
        des_init = "You are a pharmacokineticist expert in how drugs are absorbed, distributed, metabolized, and excreted (ADME). "
    elif agent_role == 'pharmacologist':
        des_init = "You are a pharmacologist specializing in pharmacodynamics and biological mechanisms. "
    des_init_con = ""
    if len(conclusion[0]) > 0:
        des_init_con = ", and past analysis, "
    des_init += f"Given a drug-drug interaction prediction problem with candidate choices{des_init_con}, please select the relevant information you need from the following: \n"

    ### definition of A-F based on DDI info
    des_init += "A. Absorption DDIs: an absorption DDI occurs when one drug alters the rate or extent of absorption and bioavailability of a second drug, leading to a decrease in its concentration and potential loss of efficacy or an increase in its concentration and potential worsening of adverse effects. \n"
    des_init += "B. Distribution DDIs: a distribution DDI occurs when one drug alters the distribution of a second drug throughout the body, typically by affecting plasma protein binding or transport, leading to changes in the free serum concentration of Drug2, which may result in altered efficacy or toxicity. \n" 
    des_init += "C. Metabolic DDIs: a Metabolic DDI occurs when one drug alters the rate of metabolism of a second drug, typically via enzyme inhibition or induction, leading to either a change in Drug2's serum concentration or an alteration in the concentration of its active or inactive metabolites. \n"
    des_init += "D. Excretion DDIs: A Excretion DDI occurs when one drug alters the rate of renal or biliary excretion of a second drug, leading to either an increase in the elimination rate and potential loss of Drug2 efficacy or a decrease in the elimination rate and potential Drug2 toxicity due to elevated serum levels. \n"
    des_init += "E. Synergistic DDIs: a synergistic DDI is an interaction where two drugs combined produce an effect (therapeutic or adverse) that is greater than the sum of the effects of each drug given alone, typically resulting in an increase in the intensity of specific pharmacodynamic activities, such as toxicity or efficacy. \n"
    des_init += "F. Antagonistic DDIs: an antagonistic DDI is an interaction where one drug opposes the effect of a second drug by competing for the same receptor or having counteracting physiological effects, resulting in a decrease in the therapeutic efficacy or an attenuation of the adverse effects of Drug2. \n" 

    des_init += "G. SMILES of two drugs. \n"
    des_init += "H. Drug targets: the targets two drugs both bind. \n"
    des_init += "I. Drug side effects: the side effects two drugs both cause. \n"
    ### try different instruction
    # des_init += "Among 6 types of DDIs, please choose 3-5 type. Please ONLY output your choices with letter sequences (from A-I) and devide them by spaces. "
    des_init += "Among 6 types of DDIs, you are required to choose more than 4 types(At least choose 4 characters from A, B, C, D, E, F). Please ONLY output your choices with letter sequences (from A-I) and devide them by spaces. "
    for k in range(data_record.lenq):
        entry_id = str(k)
        dtr_this = data_record.questions[entry_id]
        q = 'Question:' + dtr_this['question'] + '\n'
        q += dtr_this['drug_des'][0] + '\n' + dtr_this['drug_des'][1]+ '\n'
        q += 'Candidate interaction types:'
        for l in range(args.candi):
            q += dtr_this['options'][l][3:] + '\n'
        if len(conclusion[0]) > 0:
            q += "Past analysis: "
            q += conclusion[k]
        q += 'Please select information from A-I (at least choose 4 among A, B, C, D, E, F) you need from the above list to help you answer the question.'
        
        messages = [{"role": "system", "content": des_init}, {"role": "user", "content":  q},]

        prompt_processed = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_this.append(prompt_processed)

    output = pipeline.generate(prompt_this, sampling_params)

    for k in range(data_record.lenq):
        rag_selection_list.append(output[k].outputs[0].text.split())
    
    return rag_selection_list

def rag_selection_2(args, data_record, pipeline, tokenizer, sampling_params, agent_role, conclusion, agt):
    rag_selection_list = []
    prompt_this = []

    for k in range(data_record.lenq):
        des_init = f"You are a {agent_role[k]} specializing in {agt[k]}. "
        des_init_con = ""
        if len(conclusion[0]) > 0:
            des_init_con = ", and past analysis, "
        des_init += f"Given a drug-drug interaction prediction problem with candidate choices{des_init_con}, please select the relevant information you need from the following: \n"

        des_init += "A. Absorption DDIs: an absorption DDI occurs when one drug alters the rate or extent of absorption and bioavailability of a second drug, leading to a decrease in its concentration and potential loss of efficacy or an increase in its concentration and potential worsening of adverse effects. \n"
        des_init += "B. Distribution DDIs: a distribution DDI occurs when one drug alters the distribution of a second drug throughout the body, typically by affecting plasma protein binding or transport, leading to changes in the free serum concentration of Drug2, which may result in altered efficacy or toxicity. \n" 
        des_init += "C. Metabolic DDIs: a Metabolic DDI occurs when one drug alters the rate of metabolism of a second drug, typically via enzyme inhibition or induction, leading to either a change in Drug2's serum concentration or an alteration in the concentration of its active or inactive metabolites. \n"
        des_init += "D. Excretion DDIs: A Excretion DDI occurs when one drug alters the rate of renal or biliary excretion of a second drug, leading to either an increase in the elimination rate and potential loss of Drug2 efficacy or a decrease in the elimination rate and potential Drug2 toxicity due to elevated serum levels. \n"
        des_init += "E. Synergistic DDIs: a synergistic DDI is an interaction where two drugs combined produce an effect (therapeutic or adverse) that is greater than the sum of the effects of each drug given alone, typically resulting in an increase in the intensity of specific pharmacodynamic activities, such as toxicity or efficacy. \n"
        des_init += "F. Antagonistic DDIs: an antagonistic DDI is an interaction where one drug opposes the effect of a second drug by competing for the same receptor or having counteracting physiological effects, resulting in a decrease in the therapeutic efficacy or an attenuation of the adverse effects of Drug2. \n" 

        des_init += "G. SMILES of two drugs. \n"
        des_init += "H. Drug targets: the targets two drugs both bind. \n"
        des_init += "I. Drug side effects: the side effects two drugs both cause. \n"
        des_init += "Among 6 types of DDIs, you are required to choose more than 4 types(At least choose 4 characters from A, B, C, D, E, F). Please ONLY output your choices with letter sequences (from A-I) and devide them by spaces. "

        entry_id = str(k)
        dtr_this = data_record.questions[entry_id]
        q = 'Question:' + dtr_this['question'] + '\n'
        q += dtr_this['drug_des'][0] + '\n' + dtr_this['drug_des'][1]+ '\n'
        q += 'Candidate interaction types:'
        for l in range(args.candi):
            q += dtr_this['options'][l][3:] + '\n'
        if len(conclusion[0]) > 0:
            q += "Past analysis: "
            q += conclusion[k]
        q += 'Please select information from A-I (at least choose 4 among A, B, C, D, E, F) you need from the above list to help you answer the question.'
        
        messages = [{"role": "system", "content": des_init}, {"role": "user", "content":  q},]

        prompt_processed = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_this.append(prompt_processed)

    output = pipeline.generate(prompt_this, sampling_params)

    for k in range(data_record.lenq):
        rag_selection_list.append(output[k].outputs[0].text.split())
    
    return rag_selection_list

def agent1_prompts(args, character = 'executor', round_count = 0):
    with open("data/drugbank/real/prompt_template_agent1.j2", "r", encoding="utf-8") as f:
        template = Template(f.read())
    params_template = {
        "character": character,
        "iteration": round_count
    }
    prompts = template.render(**params_template)

    return prompts

def agent2_prompts(args, character = 'executor', round_count = 0, role_cont = 0):

    with open("data/drugbank/real/prompt_template_agent2.j2", "r", encoding="utf-8") as f:
        template = Template(f.read())
    params_template = {
        "role": f"You are a {character} with expertise: {role_cont}. ",
        "iteration": round_count
    }
    prompts = template.render(**params_template)

    return prompts

def obtain_agent1(args, data, ragsrc, conclusion):
    q = 'Question:' + data['question'] + '\n'
    q += data['drug_des'][0] + '\n' + data['drug_des'][1]+ '\n'
    q += 'Candidate interaction types:'
    for l in range(args.candi):
        if args.ddi_des:
            q += data['options_w_intro'][l] + '\n' ### _w_intro
        else:
            q += data['options'][l] + '\n' ### _w_intro
    
    q += "Reference drug-drug interaction examples: "

    if len(conclusion) == 0:
        intra_count = 0
        q += "DDI samples corresponding to choices: "
        for j in range(args.candi):
            for cont_ddi in data['ddi_rag'][j]:
                q += cont_ddi

        q += "Some relevant DDI samples: "
        for j in data['ddi_rag_intra']:
            if j[0] in ragsrc:
                q += j[1]
                intra_count += 1
            if intra_count == 5:
                break

        if "G" in ragsrc or ("H" in ragsrc and len(data['bind_gene']) > 0) or ("I" in ragsrc and len(data['side_effect']) > 0):
            q += "Other relevant information: "
        if "G" in ragsrc: #SMILES
            q += "The SMILES of the two drugs: "
            q += data['drugs'][0] + ": " + data['smiles'][0] + "; "
            q += data['drugs'][1] + ": " + data['smiles'][1] + ". \n"
        if "H" in ragsrc: # Binding targets
            q += data['bind_gene']
        if "I" in ragsrc: # Having side effects
            q += data['side_effect']

    if len(conclusion) > 0:
        q += "The answer of other agents in the last round:"
        q += conclusion

    return q

def conclusion_agent(args, agent_role, out_file, data_record, result_file, round, llm_objs, stop_flag):
    pred = {}
    result_str = {}
    stop_flag_this, conclusion = [], []

    reconcile = 0

    for j in agent_role:
        pred[j], label, result_str[j] = check_results(args, out_file, j, data_record, reconcile)

    pipeline, tokenizer, sampling_params = llm_objs[0], llm_objs[1], llm_objs[2]
    if round < args.debate_round - 1:
        with open("data/drugbank/real/prompt_template_conclusion2.j2", "r", encoding="utf-8") as f:
            template = Template(f.read())
            params_template = {}
    else:
        with open("data/drugbank/real/prompt_template_conclusion.j2", "r", encoding="utf-8") as f:
            template = Template(f.read())
            params_template = {"use_prob": 1}
    prompts = template.render(**params_template)
    prompt_this = []
    id_map, prompt_count = [], 0
    for k in range(data_record.lenq):
        if stop_flag[k] == 0:
            id_map.append(prompt_count)
            prompt_count += 1
            entry_id = str(k)
            dtr_this = data_record.questions[entry_id]
            q = 'Question:' + dtr_this['question'] + '\n'
            q += dtr_this['drug_des'][0] + '\n' + dtr_this['drug_des'][1]+ '\n'
            q += 'Candidate interaction types:'
            for l in range(args.candi):
                q += dtr_this['options'][l] + '\n'
            q += 'The answer of other agents: \n'
            for j in range(len(agent_role)):
                # q += f"{agent_role[j]}: {out_file[k][agent_role[j]]['answer']}\n"
                q += f"Agent {str(j)}: {out_file[k][agent_role[j]]['answer']}\n"

            messages = [{"role": "system", "content": prompts}, {"role": "user", "content":  q},]

            prompt_processed = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt_this.append(prompt_processed)
        else:
            id_map.append(-1)
    output = pipeline.generate(prompt_this, sampling_params)
    answer_dict = {}
    for k in range(data_record.lenq):
        if stop_flag[k] == 0:
            answer = output[id_map[k]].outputs[0].text
            if round == args.debate_round - 1:
                answer_dict[k] = {'conclusion': {'answer': answer, 'text_problem': data_record.questions[str(k)]['drugs']}}
            else:
                if "yes" in answer[:6] or "Yes" in answer[:6]:
                    conclusion.append('')
                    stop_flag_this.append(1)
                    answer_dict[k] = {'conclusion': {'answer': answer, 'text_problem': data_record.questions[str(k)]['drugs']}}
                else:
                    conclusion.append(answer)
                    stop_flag_this.append(0)
                    answer_dict[k] = {'conclusion': {'answer': ' ', 'text_problem': data_record.questions[str(k)]['drugs']}}
            out_file[k][f'conclusion_round_{round}'] = {'prompt': prompt_this[id_map[k]],'answer': answer}
        else:
            out_file[k][f'conclusion_round_{round}'] = out_file[k][f'conclusion_round_{round-1}']
            answer_dict[k] = {'conclusion': {'answer': out_file[k][f'conclusion_round_{round-1}']['answer'], 'text_problem': data_record.questions[str(k)]['drugs']}}
            conclusion.append('')
            stop_flag_this.append(1)
    pred_clu, label, result_general = check_result_agent1(args, answer_dict, 'conclusion', data_record)
    out_file[f'round_{round}'] = {
        'final_pred': pred_clu,
        'args': vars(args),
        'agent_results': result_str,
        'general_results': result_general
    }
    result_file[f'round_{round}'] = {
        'agent_results': result_str,
        'general_results': result_general
    }
    return stop_flag_this, conclusion


def check_result_agent1(args, ans_file, role, data_record):
    total_questions = 0
    with open('data/drugbank/real/DB_DDI_rel.json', 'r') as f:
        relation_vocab = json.load(f)
        labmap = {v.get('name', 'Unknown'): int(k) for k, v in relation_vocab.items()}

    labels = []
    preds = []
    confidence = []

    if args.st == 'S1':
        with open('data/drugbank/real/DB_S1test_pred.json', 'r') as f:
            ana_result = json.load(f)
    elif args.st == 'S2':
        with open('data/drugbank/real/DB_S2test_pred.json', 'r') as f:
            ana_result = json.load(f)

    wrong = 0
    
    for j in range(data_record.lenq):
        if len(ans_file[j][role]['answer']) > 30:
            answer_str = ans_file[j][role]['answer'][:30]
        else:
            answer_str = ans_file[j][role]['answer']

        drug1, drug2, template_string, r_id = ans_file[j][role]['text_problem']
        gold_answer = template_string
        gold_answer = gold_answer[:-1]  # delete .
        labels.append(labmap[template_string])

        # Extract option letter from answer (A, B, C, D, E)
        option_match = re.search(r'\b([A-E])\.?\b', answer_str)
        if option_match:
            option_letter = option_match.group(1)
            option_index = ord(option_letter) - ord('A')  # Convert A->0, B->1, C->2, etc.
            
            # Get the corresponding prediction from the top 5 candidates
            if option_index < len(ana_result[total_questions]['predictions'][:args.candi]):
                pred = ana_result[total_questions]['predictions'][option_index]['relation_id']
            else:
                pred = ana_result[total_questions]['predictions'][0]['relation_id']
                wrong += 1
        else:
            pred = ana_result[total_questions]['predictions'][0]['relation_id']
            wrong += 1

        preds.append(pred)
        total_questions += 1
    
    print(f"Wrong frequence: {wrong}.")

    # Calculate and print metrics
    if total_questions > 0:
        acc_abc =  accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        kappa_score = cohen_kappa_score(labels, preds)
        out_str = f" ACC: {acc_abc:.4f} F1: {f1:.4f} Kappa: {kappa_score:.4f}"
        print(out_str)
    else:
        print("No valid questions processed.")
        out_str = ' '

    print('total question:', total_questions)

    return preds, labels, out_str
