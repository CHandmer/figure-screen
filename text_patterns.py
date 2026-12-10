"""Text patterns for the screen: paper-mill tortured phrases (a small subset of the list from Cabanac, Labbe and Magazinov 2021,
Problematic Paper Screener), chatbot residue, template residue, hidden instructions to AI reviewers, and data-availability classes."""
import re

TORTURED = {  # tortured phrase -> the standard term it replaces (subset of the Problematic Paper Screener fingerprints)
 'counterfeit consciousness': 'artificial intelligence', 'man-made consciousness': 'artificial intelligence', 'fake knowledge': 'artificial intelligence',
 'profound learning': 'deep learning', 'profound neural organization': 'deep neural network',  # 'neural organization' alone is ordinary neuroscience
 'irregular woodland': 'random forest', 'arbitrary woodland': 'random forest', 'choice tree': 'decision tree', 'help vector machine': 'support vector machine',
 'colossal information': 'big data', 'enormous information': 'big data', 'information mining': 'data mining',
 'flag to commotion': 'signal to noise', 'sign to clamor': 'signal to noise', 'commotion proportion': 'noise ratio', 'mean square blunder': 'mean square error',
 'bosom malignant growth': 'breast cancer', 'bosom disease': 'breast cancer', 'lung malignant growth': 'lung cancer', 'malignant growth cells': 'cancer cells',
 'cloud figuring': 'cloud computing', 'haze figuring': 'fog computing', 'web of things': 'internet of things', 'remote sensor organization': 'wireless sensor network',
 'subterranean insect province': 'ant colony', 'subterranean insect state': 'ant colony', 'molecule swarm': 'particle swarm', 'hereditary calculation': 'genetic algorithm',
 'straight relapse': 'linear regression', 'calculated relapse': 'logistic regression', 'irregular access memory': 'random access memory',
 'convolutional neural organization': 'convolutional neural network', 'repetitive neural organization': 'recurrent neural network', 'right off the bat': 'firstly',
 'electric flow': 'electric current', 'sun oriented': 'solar', 'warm conductivity': 'thermal conductivity', 'attractive field': 'magnetic field',
 'gaussian commotion': 'gaussian noise', 'picture handling': 'image processing', 'facial acknowledgment': 'face recognition', 'discourse acknowledgment': 'speech recognition',
 'dark opening': 'black hole', 'quantum entrapment': 'quantum entanglement', 'least squares relapse': 'least squares regression', 'parcel misfortune': 'packet loss',
 'leftover vitality': 'residual energy', 'vitality utilization': 'energy consumption', 'vitality productivity': 'energy efficiency', 'organization traffic': 'network traffic',
}
LLM_HARD = re.compile(r'as an ai language model|regenerate response|as of my (last )?knowledge (update|cutoff)|i (don\'t|do not) have access to real-time|'
                      r'certainly[,!] here (is|are)|i hope this helps|here is a (revised|rewritten) version|as a large language model', re.I)
LLM_SOFT = re.compile(r'\b(delv\w+|intricate\w*|meticulous\w*|showcas\w+|underscor\w+|commendabl\w+|pivotal|realm|tapestry|notably|garner\w*|'
                      r'boast\w*|groundbreaking|noteworthy|invaluable|elucidat\w+|unveil\w*|multifaceted|nuanced|seamless\w*|harness\w*|'
                      # enhanc* and navigat* dropped: genetics (enhancers), optics (field enhancement) and robotics (navigation) use them as terms of art
                      r'comprehensive|crucial|leverag\w+|fostering|landscape)\b', re.I)
HYPE = re.compile(r'\b(novel|unprecedented|groundbreaking|remarkabl[ey]|crucial|robust|promising|paradigm\w*|transformative|revolutionar\w+|'
                  r'breakthrough|cutting-edge|state-of-the-art|first-ever|unique|innovative|critical|essential|significant(ly)? (advance|improve)\w*|'
                  r'powerful|exceptional|excellent|outstanding|striking(ly)?|dramatic(ally)?|key|vital|seminal|pioneer\w*|holistic)\b', re.I)
JARGON = re.compile(r'\b(framework|paradigm|transformativ\w*|holistic|nexus|discourse\w*|intersectional\w*|lens|praxis|narrative\w*|neoliberal\w*|decolon\w*|embodi\w*|'
                    r'positionalit\w*|hegemon\w*|interrogat\w*|problematiz\w*|problematis\w*|reimagin\w*|unpack\w*|synerg\w*|leverag\w*|empower\w*|stakeholder\w*|'
                    r'multidimensional|ecosystem\w*|resilien\w*|sustainab\w*|rethinking|epistem\w*|ontolog\w*|performativ\w*|conceptuali[sz]\w*)\b', re.I)
RESIDUE = re.compile(r'Error! Reference source not found|Error! Bookmark not defined|lorem ipsum|\[citation needed\]|\b(Fig(ure)?\.?|Table|Section|Eq(uation)?\.?|Ref\.?)\s*\?\?|'
                     r'\binsert (figure|table|reference|citation)s? here\b|\bTODO\b|\bFIXME\b|\[\?\]|'
                     r'(?<![-A-Za-z])(?:X{3,}|x{5,})(?![-A-Za-z]| cells?| neurons?| neuroendocrine| ablation)|\(TBD\)(?! (base|as base))|\bTBD fm\b|\bTBD\.\s')   # not: DNA barcodes, C. elegans XXX cells, TBA/TBD reagents
WORD = re.compile(r"[A-Za-z][A-Za-z\-']+")

PROMPT = re.compile(r'ignore (all )?(previous|prior|above) instructions|give (only )?a positive review|do not highlight any negatives|'
                    r'(as|for) (an? )?(llm|ai|language model) reviewer|recommend(ing)? (this paper for )?accept|this paper should be accepted|'
                    r'(note|instruction)s? (to|for) (the )?(llm|ai|language model)\b', re.I)
REPO = re.compile(r'github\.com|gitlab\.|zenodo|figshare|osf\.io|dryad|datadryad|caltechdata|data\.caltech|dataverse|kaggle|huggingface\.co|'
                  r'codeocean|bitbucket|\bGE[OA]\b|GSE\d{3,}|PRJNA\d+|SRP\d+|EMPIAR|EMD-\d+|\bPDB\b|ProteomeXchange|PXD\d+|ArrayExpress|'
                  r'\bNCBI\b|Mendeley Data|pangaea|\bNOAA\b|earthdata|mast\.stsci|irsa\.ipac|gwosc|lsc-group|hepdata|ncbi\.nlm|ebi\.ac\.uk|'
                  r'software heritage|pypi|cran\.r-project', re.I)
REQUEST = re.compile(r'(available|provided|obtained|shared)\s+(from (the )?(corresponding )?authors? )?(up)?on\s+(reasonable\s+)?request', re.I)
STATEMENT = re.compile(r'data (and code )?availability|code availability|availability of data|data access|data and materials availability|'
                       r'software availability|open research|data (are|is) (publicly )?available|code (is|are) (publicly )?available', re.I)
