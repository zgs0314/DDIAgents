import torch
import json
from jinja2 import Template
import random

class Data_record():
    def __init__(self, args, pathfile, candfile):
        self.args = args
        self.pathfile, self.candfile = pathfile, candfile

        ### Here include relevant information

        with open('data/drugbank/real/DB_DDI_rel.json', 'r') as f:
            relation_v = json.load(f)
            self.relation_vocab = {int(k): v.get('name', 'Unknown') for k, v in relation_v.items()}
        
        with open('data/drugbank/real/DB_all_node.json', 'r') as f:
            self.entity_vocab = json.load(f)

        with open('data/drugbank/real/biogpt-description-all.jsonl', 'r') as f:
            self.drug_descriptions = [json.loads(line) for line in f if line.strip()]

        with open('data/drugbank/real/id2smiles.json', 'r') as f:
            self.id2smiles = json.load(f)

        with open('data/drugbank/real/ddi_explanation.json', 'r') as f:
            self.ddi_des = json.load(f)

        with open(f'data/drugbank/real/path/{args.st}_retrieval_10.json', 'r') as f:
            self.rag_tripletset = json.load(f)

        with open(f'data/drugbank/real/path/out_of_samp_{args.st}_retrieval_5.json', 'r') as f:
            self.rag_triplet_intra = json.load(f)

        with open(candfile, 'r') as f:
            self.candidates = json.load(f)
        
        with open(pathfile, 'r') as f:
            self.pathdata = json.load(f)
        
        with open(f"data/drugbank/real/path/hop2_test_{args.st}.json", 'r') as f:
            self.bionet_data = json.load(f)

        self.lenq = len(self.pathdata)
        
        self.questions = {}

        num_candidates = min(args.candi, 10)
        for i in range(self.lenq):
            entry_id = str(i)
            drug_h, drug_t = self.pathdata[entry_id]['name'][0], self.pathdata[entry_id]['name'][1]
            question_text = f"What is the drug-drug interaction type between {drug_h} and {drug_t}?"
            relation = self.relation_vocab.get(self.pathdata[entry_id]['triplet'][2], 'Unknown')

            smiles = (self.id2smiles.get(str(self.pathdata[entry_id]['triplet'][0]), ''), self.id2smiles.get(str(self.pathdata[entry_id]['triplet'][1]), ''))

            options = ['A.', 'B.', 'C.', 'D.', 'E.', 'F.', 'G.', 'H.', 'I.', 'J.']

            cand_entry = self.candidates[i]
            pred_list = cand_entry['predictions']
            top_relation_ids = [pred['relation_id'] for pred in pred_list[:10]]
            top_probs = [pred['probability'] for pred in pred_list[:10]]
            top_relation_names = [self.relation_vocab.get(r_id, 'Unknown') for r_id in top_relation_ids]

            options_text, option_text_wocand, option_w_intro = [], [], []

            gold_answer = 0
            for index in range(num_candidates):
                options_text.append(f"{options[index]} {top_relation_names[index][:-1]}(probability: {top_probs[index]:.3f})")
                option_w_intro.append(f"{options[index]} {top_relation_names[index][:-1]}(probability: {top_probs[index]:.3f}): {self.ddi_des[str(top_relation_ids[index])]['explanation']}")
                option_text_wocand.append(f"{options[index]} {top_relation_names[index][:-1]}")
                if self.candidates[index] == self.pathdata[entry_id]['triplet'][2]:
                    gold_answer = options[index][:-1]
            
            if gold_answer == 0:
                gold_answer = 'X'
            
            drug_des = [f"{drug_h}: {self.drug_descriptions[self.pathdata[entry_id]['triplet'][0]]['intro']}", f"{drug_t}: {self.drug_descriptions[self.pathdata[entry_id]['triplet'][1]]['intro']}"]

            ddi_rag = []
            for k in range(args.candi):
                ddi_rag.append([])
                if len(self.rag_tripletset[i]['neighbors_triples'][k]) < 20:
                    rgg = len(self.rag_tripletset[i]['neighbors_triples'][k])
                else:
                    rgg = args.RAG_type_num
                for l in range(rgg):
                    select_triplet = self.rag_tripletset[i]['neighbors_triples'][k][l]
                    ddi_rag[k].append(options[k] +  relation_v[str(select_triplet[2])]['name'].replace('#Drug1', self.entity_vocab[str(select_triplet[0])]['name']).replace('#Drug2', self.entity_vocab[str(select_triplet[1])]['name']) + '\n')

            ddi_rag_intra = []
            for l in self.rag_triplet_intra[i]["neighbors_triples"]:
                DDI_class, select_triplet = l[0], l[1]
                ddi_rag_intra.append((DDI_class, relation_v[str(select_triplet[2])]['name'].replace('#Drug1', self.entity_vocab[str(select_triplet[0])]['name']).replace('#Drug2', self.entity_vocab[str(select_triplet[1])]['name']) + '\n'))

            side_effect, bind_gene = "", ""
            if "cause" in self.bionet_data[entry_id]:
                if len(self.bionet_data[entry_id]['cause']) > 10:
                    choosed_samples = random.sample(self.bionet_data[entry_id]['cause'], 10)
                else:
                    choosed_samples = self.bionet_data[entry_id]['cause']
                side_effect = f"{drug_h} and {drug_t} both cause following side effects: " + ", ".join([j.split('::')[1] for j in choosed_samples]) + ".\n"

            if "bind" in self.bionet_data[entry_id]:
                if len(self.bionet_data[entry_id]['bind']) > 5:
                    choosed_samples = random.sample(self.bionet_data[entry_id]['bind'], 5)
                else:
                    choosed_samples = self.bionet_data[entry_id]['bind']
                bind_gene = f"{drug_h} and {drug_t} both bind following genes: " +  ", ".join([j.split('::')[1] for j in choosed_samples]) + ".\n"


            question_dict = {
                'id': entry_id,
                'question': question_text,
                'drugs': [drug_h, drug_t, relation, self.pathdata[entry_id]['triplet'][2]],
                'smiles': smiles,
                'candidates': top_relation_names,
                'candidates_ids': top_relation_ids, 
                'probs': top_probs,
                'options': options_text,
                'options_wocand': option_text_wocand,
                'options_w_intro': option_w_intro,
                'code': self.pathdata[entry_id]['triplet'],
                'drug_des': drug_des,
                'ddi_rag': ddi_rag,
                'ddi_rag_intra': ddi_rag_intra,
                'side_effect': side_effect,
                'bind_gene': bind_gene
            }

            self.questions[str(i)] = question_dict
        
