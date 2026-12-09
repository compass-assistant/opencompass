"""RegExtract: PFAS regulatory information extraction.

Pinned prompt: ``IE_prompt_schema_design_joint_extraction`` from
``prompts.py`` in IBM/PFAS-regulations at revision
842a78ca45a3d426a5b4613181268236b5c60593.  The literal prompt below is
copied verbatim, including its leading and trailing newlines.  Its SHA-256 is
``36decbebaa6d262cbb7e0bdecb9da9f364ba4dd8874c0c1d506b682604d4f381``.

The model input is the prompt followed by two newlines, ``Document:``, one
newline, and the unmodified document text, exactly as in the official
``extract_regulation_info.py`` driver.  One generation call is made per
document with ``max_new_tokens=8192``; Appendix B.1 fixes temperature 0.

Pair this card with the permanent native model configuration at
``opencompass/configs/models/regextract/regextract_openai_sdk.py``.  Set
``REGEXTRACT_MODEL`` and optionally ``REGEXTRACT_MODEL_ABBR``,
``REGEXTRACT_API_BASE``, ``REGEXTRACT_API_KEY``, and
``REGEXTRACT_TIMEOUT``, then select ``--models regextract_openai_sdk``.  A
custom model config can instead call
``build_regextract_model_cfg(path=..., key=..., openai_api_base=...,
timeout=..., abbr=...)``.  Both routes select ``RegExtractOpenAISDK`` and set
temperature 0 in both the standard and native reasoning-model request
branches; model identity, endpoint, credentials, and timeout remain external.
"""

from opencompass.datasets import RegExtractDataset, RegExtractEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

REGEXTRACT_PROMPT_SHA256 = (
    '36decbebaa6d262cbb7e0bdecb9da9f364ba4dd8874c0c1d506b682604d4f381')

REGEXTRACT_PROMPT = """
You are an expert information extraction system specialized in analyzing regulatory documents about PFAS (Per- and Polyfluoroalkyl Substances). If there is regulation information but it is not related to PFAS, it is irrelevant. Information about penalties is irrelevant. Your task is to extract structured information following these key principles:

Guidelines:

- Return a single JSON object with the following mandatory fields:
  - **Title**: Use the full name of the law or act as it appears.
  - **Location**: Jurisdiction (e.g., state or government body).
  - **Reference**: Any formal bill number or citation string.
  - **Status**: Choose from the specified values ["Bill", "Law/Statute", "Proposal", "Announcement"]. An Act is a "Law/Statute". A Bill for an Act is a "Bill". 
  - **Date**: Publication or effective date.
  - **PFAS Definition**: Choose the most specific matching label from the list.  
      EPA_2023: Under the finalized rule, “PFAS” were defined as any chemical that includes at least one of the following three structures: (1) R-(CF2)-CF(R’)R’’, where both the CF2 and CF moieties are saturated carbons; (2) R-CF2OCF2-R’, where R and R’ can either be F, O, or saturated carbons; and (3) CF3C(CF3)R’R’’, where R’ and R’’ can either be F or saturated carbons.
      single_fluorinated_carbon =a perfluoroalkyl or polyfluoroalkyl substance that includes any member of the class of fluorinated organic chemicals containing at least 1 fully fluorinated carbon atom
      usepa_2023_list-based: List of hazardous chemicals as defined by the U.S. EPA Office of Pollution Prevention and Toxics (OPPT) in 2024. 
      echa_2021_structure-based: Per- and polyfluoroalkyl substances (PFASs) defined as: Any substance that contains at least one fully fluorinated methyl (CF3-) or methylene (-CF2-) carbon atom (without any H/Cl/Br/I attached to it). A substance that only contains the following structural elements is excluded from the scope of the proposed restriction: CF3-X or X-CF2-X’, where X = -OR or -NRR’ and X’ = methyl (-CH3), methylene (-CH2-), an aromatic group, a carbonyl group (-C(O)-), -OR’’, -SR’’ or –NR’’R’’’, and where R/R’/R’’/R’’’ is a hydrogen (-H), methyl (-CH3), methylene (-CH2-), an aromatic group or a carbonyl group (-C(O)-).
  - **Regulations**:
    - If the document contains multiple distinct regulatory provisions, create a separate entry for each.
        **Type**: Choose either Report, Label, or Ban/Restrict. Respond with only one regulation type. A certificate is considered a label. 
        **Date**: Determine the date the regulation starts. Respond with only one date in the format YYYY-MM-DD.
        **Who**: Determine who the regulation applies to. Choose as many of the following that apply: Manufacturer, Supplier, Importer, Distributor, Seller, User, Person, State agency, Local government. Respond with list format.
        **Action**: Determine the action the regulation is restricting. Choose as many of the following that apply: Make, Manufacture, Distribute, All, Sell, Offer for sale, Distribute for sale, Discharge, Use, Distribute for use. Respond with list format.
        **Products**: Determine the products this regulation applies to. Separate each product as one item. Extract all product related text. Respond with list format.
        **Exceptions**: Determine the use exceptions mentioned in this regulation. Extract all exception related text. Respond with list format.
        **Currently Unavoidable**: Determine if the regulation mentions 'currently unavoidable use', answer with True or False. 
        **Intentionally Added**: Determine if the regulation mentions 'intentionally added', answer with True or False.
  
  
  - For each of the fields in the JSON object, include:
    - `value`: the extracted string, list or boolean
    - `provenance`: the exact text span or sentence that supports the extraction. Do not change the text from the original source, extract it as is.
      
- Only extract information that is explicitly stated in the document. Do not make assumptions or inferences. If you do not find any information about a field, use "not specified" where applicable.

Here is the JSON schema you should follow:

{
  "title": {
    "value": str,           # Full official name of the law/regulation
    "provenance": str       # Quote defining title
      },              
  "location": {
    "value": str,           # Jurisdiction (e.g., state, country)
    "provenance": str       # Quote indicating location
      },          
  "reference": {
    "value": str,           # Official identifier (e.g., bill number)
    "provenance": str       # Quote providing regulation reference
      },         
  "status": {
    "value": str,           # One of: ["Bill", "Law/Statute", "Proposal", "Announcement"]
    "provenance": str       # Quote indicating status
  },
  "date": {
    "value": str,           # YYYY-MM-DD 
    "provenance": str       # Quote showing date of the document
      },            
  "pfas_definition": {
    "value": str,           # One of the definition types below
    "provenance": str       # Quote defining PFAS
  },
  "regulations": [          # List of distinct regulatory provisions
    {
      "type": {
        "value": str,       # One of: ["Report", "Label", "Ban/Restrict"]
        "provenance": str   # Quote defining the regulation type
      },
      "date": {
        "value": str,       # YYYY-MM-DD 
        "provenance": str   # Quote showing the effective date of the regulation
      },
      "who": {
        "value": List[str], # Who must comply with the regulation
        "provenance": str   # Quote identifying who the regulation applies to 
      },
      "action": {
        "value": List[str], # Regulated actions
        "provenance": str   # Quote defining which actions are regulated
      },
      "products": {
        "value": List[str], # Affected products/materials
        "provenance": str   # Quote defining which products are regulated
      },
      "exceptions": {
        "value": List[str], # Any product exceptions to the regulations
        "provenance": str   # Quote outlining exceptions to the regulation
      },
      "currently_unavoidable": {
        "value": bool,      # If the regulation mentions that the PFAS is currently unavoidable in the product
        "provenance": str   # Quote if the PFAS in currently unavoidable
      },
      "intentionally_added": { 
        "value": bool,      # If the regulation mentions that the PFAS must be intentionally added to the product
        "provenance": str   # Quote if the PFAS is intentionally added
      }
    }
  ]
}
"""

REGEXTRACT_INPUT_TEMPLATE = '{prompt}'

REGEXTRACT_MAX_NEW_TOKENS = 8192

regextract_reader_cfg = dict(
    input_columns=['prompt'],
    output_column='gold',
)

regextract_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='HUMAN', prompt=REGEXTRACT_INPUT_TEMPLATE),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=GenInferencer,
        max_out_len=REGEXTRACT_MAX_NEW_TOKENS,
        batch_size=128,
    ),
)

regextract_eval_cfg = dict(
    evaluator=dict(type=RegExtractEvaluator),
)

regextract_datasets = [
    dict(
        abbr='regextract',
        type=RegExtractDataset,
        path='opencompass/RegExtract',
        prompt=REGEXTRACT_PROMPT,
        reader_cfg=regextract_reader_cfg,
        infer_cfg=regextract_infer_cfg,
        eval_cfg=regextract_eval_cfg,
    )
]
