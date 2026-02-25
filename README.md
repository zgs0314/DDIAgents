## Code for DDIAgents: Predicting Drug Interactions by a Multi-Agent System with Dynamic Knowledge Flow

### Setup Environment

```bash
# Create and activate Conda environment
conda create -n ddiagents python=3.10
conda activate ddiagents

# Install dependencies
# We provide the exact versions of packages we use
pip install -r DDI_ben/requirements.txt
```

### Deploy LLM

We download Qwen2.5-7B-Instruct from modelscope, you can also try other LLM models. 

```bash
modelscope download --model 'Qwen2.5-7B-Instruct' --local_dir './LLMs'
```

### Download Data

Our data is uploaded on this [link](https://cloud.tsinghua.edu.cn/d/1c83c43f005f43a1a9ac/). 
Please put the data at the following path: 'data/drugbank/real'. 

### Running the Code

To run DDIAgents, you can run the code as follows:

```bash
python main.py --st S2
```