#!/usr/bin/env python3
"""Build compact species-level biogeographic range table from IOC World Bird List v15.2.

Reads BOTH species rows (columns F, G, K, L, M, N) and ALL subspecies rows (column H
with columns M, N) from ``ioc152.xlsx``, plus cross-maps OpenFauna taxonomic synonyms
from ``birdcull/data/names-*.json`` so 100% of BioCLIP / OpenFauna birds receive
accurate, strict species-level realm codes without coarse ``PAL``/``OR`` fallbacks
that leak Middle Eastern, African, European, Philippine, Taiwan-only, or Japan-only
species into China Mainland (``cn``).

Usage:
    python3 scripts/build_species_ranges.py /path/to/ioc152.xlsx
"""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from birdcull.taxonomy import bird_taxonomy, normalize  # noqa: E402

OUT_PATH = REPO_ROOT / 'birdcull' / 'data' / 'species_ranges.json'

# Stable output code order
REALM_ORDER = ('cn', 'tw', 'jp', 'kr', 'sea', 'sa', 'me', 'ca', 'eu', 'af', 'na', 'sam', 'oc', 'an')

# ---------------------------------------------------------------------------
# Explicit curated fixes for the ~12 vague monotypic IOC entries & pelagic/synonym edge cases
# ---------------------------------------------------------------------------
MONO_REALM_OVERRIDES: dict[str, set[str]] = {
    # Widespread Holarctic / Palearctic waterfowl & cranes with bare M='widespread' / 'n Eurasia'
    'Spatula clypeata': {'cn', 'tw', 'jp', 'kr', 'eu', 'na', 'sa', 'sea', 'af', 'me', 'ca'},
    'Mareca penelope': {'cn', 'tw', 'jp', 'kr', 'eu', 'sa', 'sea', 'af', 'me', 'ca'},
    'Anas acuta': {'cn', 'tw', 'jp', 'kr', 'eu', 'na', 'sa', 'sea', 'af', 'me', 'ca'},
    'Aythya fuligula': {'cn', 'tw', 'jp', 'kr', 'eu', 'sa', 'sea', 'af', 'me', 'ca'},
    'Grus grus': {'cn', 'kr', 'eu', 'sa', 'sea', 'af', 'me', 'ca'},
    # True non-China monotypic vague entries
    'Ardeola ralloides': {'eu', 'af', 'me', 'ca'},          # Squacco Heron (W Palearctic + Africa only)
    'Dendrocygna bicolor': {'na', 'sam', 'af', 'sa', 'sea'}, # Fulvous Whistling Duck
    'Hemicircus canente': {'sa', 'sea'},                     # Heart-spotted Woodpecker
    # Curated China / SW China / Tibetan Plateau / E Palearctic monotypic species with terse IOC M strings
    'Sarcogyps calvus': {'cn', 'sa', 'sea'},                     # Red-headed Vulture (SW Yunnan + S/SE Asia)
    'Oriolus oriolus': {'cn', 'eu', 'af', 'me', 'ca'},           # Eurasian Golden Oriole (breeds NW Xinjiang)
    'Tetraophasis szechenyii': {'cn', 'sa'},                     # Buff-throated Partridge (SW China/Tibet)
    'Zosterops erythropleurus': {'cn', 'kr', 'sea'},             # Swinhoe's White-eye (NE/E China -> SE Asia)
    'Terpsiphone atrocaudata': {'cn', 'tw', 'jp', 'kr', 'sea'},  # Japanese Paradise Flycatcher (E China migrant)
    'Anser indicus': {'cn', 'sa', 'ca'},                         # Bar-headed Goose (Qinghai/Tibet/Xinjiang -> India)
    'Tadorna ferruginea': {'cn', 'sa', 'sea', 'ca', 'me', 'eu', 'af'},  # Ruddy Shelduck (Tibet/Qinghai/Inner Mongolia)
    'Cygnus olor': {'cn', 'ca', 'eu', 'me', 'sa', 'af'},         # Mute Swan (Xinjiang/Inner Mongolia/Gansu)
    'Circus cyaneus': {'cn', 'jp', 'kr', 'sa', 'ca', 'eu', 'me', 'af'}, # Hen Harrier (widespread winter China)
    'Gyps himalayensis': {'cn', 'sa', 'ca'},                     # Himalayan Vulture (Tibet/Qinghai/Sichuan/Xinjiang)
}

# Explicit exclusions from China Mainland (cn) for known edge cases
CN_EXPLICIT_DENY: set[str] = {
    'Fregata andrewsi',       # Christmas Island Frigatebird (Christmas I. / offshore Sunda & S China Sea)
    'Calidris pusilla',       # Semipalmated Sandpiper (NE Chukotka + Alaska -> Americas only)
    'Calidris subruficollis', # Buff-breasted Sandpiper (Arctic NA/Chukotka -> S America only)
    'Ardenna grisea',         # Sooty Shearwater (pelagic open ocean)
    'Ardenna tenuirostris',   # Short-tailed Shearwater (pelagic Pacific)
    'Puffinus nativitatis',   # Christmas Shearwater (tropical Pacific islands)
    'Uria aalge',             # Common Murre (North Atlantic / Bering / N Japan pelagic, not regular China)
    'Uria lomvia',            # Thick-billed Murre (Arctic / Bering pelagic)
    'Anas diazi',             # Mexican Duck
    'Anas wyvilliana',        # Hawaiian Duck
    'Anas superciliosa',      # Pacific Black Duck
    'Anas fulvigula',         # Mottled Duck
    'Anas rubripes',          # American Black Duck
}

# Explicit OpenFauna taxonomic synonyms not present verbatim in IOC v15.2 (lumps/splits)
OPENFAUNA_SYNONYM_MAP: dict[str, tuple[str, set[str] | None]] = {
    # (ioc_target_scientific_or_empty, explicit_realms_or_None)
    'Parus minor': ('', {'cn', 'jp', 'kr'}),                          # Japanese / Eastern Great Tit (lumped into P. major in IOC 15.2)
    'Charadrius mongolus': ('Anarhynchus mongolus', None),            # Lesser / Siberian Sand Plover
    'Apus salimalii': ('', {'cn'}),                                   # Salim Ali's Swift (Tibet/Qinghai/Sichuan)
    'Phylloscopus occisinensis': ('', {'cn'}),                        # Alpine Leaf Warbler (W/C China)
    'Cecropis striolata': ('', {'cn', 'tw', 'sea', 'sa'}),            # Striated Swallow
    'Cyanoderma ambiguum': ('', {'cn', 'sa', 'sea'}),                 # Buff-chested Babbler (SW Yunnan/NE India/Myanmar)
    'Acanthis hornemanni': ('Acanthis flammea', None),                # Arctic Redpoll (lumped in IOC 15.2)
    'Acanthis cabaret': ('', {'eu', 'oc'}),                           # Lesser Redpoll (Europe, intro NZ)
    'Acrocephalus baeticatus': ('', {'af'}),                          # African Reed Warbler (Africa only!)
    'Aepyornis maximus': ('', {'af'}),                                # Extinct Madagascar
    'Asthenes sclateri': ('', {'sam'}),                               # Puna Canastero (Andes)
    'Calendulauda alopex': ('', {'af'}),                              # Foxy Lark (E Africa)
    'Caprimulgus nigriscapularis': ('', {'af'}),                      # Black-shouldered Nightjar (Africa)
    'Celeus grammicus': ('', {'sam'}),                                # Scale-breasted Woodpecker (Amazonia)
    'Colluricincla rufogaster': ('', {'oc'}),                         # Rufous Shrikethrush (Australia/NG)
    'Dinornis robustus': ('', {'oc'}),                                # Extinct NZ Moa
    'Empidonax occidentalis': ('', {'na'}),                           # Cordilleran Flycatcher (W NA)
    'Formicarius destructus': ('', {'sam'}),                          # Black-hooded Antthrush (Colombia/Ecuador)
    'Horornis vulcanius': ('', {'sea'}),                              # Sunda Bush Warbler (Indonesia/Philippines)
    'Lichmera limbata': ('', {'sea'}),                                # Indonesian Honeyeater (Bali/Lesser Sundas)
    'Lichmera lombokia': ('', {'sea'}),                               # Scaly-crowned / Sunda Honeyeater (Lesser Sundas)
    'Meliphaga mimikae': ('', {'oc'}),                                # Mottled Honeyeater (New Guinea)
    'Ochthoeca salvini': ('', {'sam'}),                               # Tumbes Tyrant (Peru/Ecuador)
    'Pachycephala fulvotincta': ('', {'sea'}),                        # Rusty-breasted Whistler (Lesser Sundas)
    'Pteruthius ripleyi': ('', {'sa'}),                               # Himalayan Shrike-Babbler (W/C Himalayas)
    'Rhinopomastus castaneiceps': ('', {'af'}),                       # Forest Scimitarbill (C/W Africa)
    'Serpophaga munda': ('', {'sam'}),                                # White-bellied Tyrannulet (S America)
    'Trachyphonus purpuratus': ('', {'af'}),                          # Yellow-billed Barbet (W/C Africa)
    'Vanellus cayanus': ('', {'sam'}),                                # Pied Lapwing (S America)
}

# ---------------------------------------------------------------------------
# Strict word-boundary geographic patterns
# ---------------------------------------------------------------------------
def _clean_range_text(text: str) -> str:
    """Remove misleading ocean/peninsula substrings and introduced clauses."""
    t = str(text or '')
    # Strip "; introduced ..." or "(introduced ...)" so feral populations don't distort native ranges
    t = re.split(r';\s*introduced\b|\(\s*introduced\b', t, maxsplit=1, flags=re.I)[0]
    # Replace sea/peninsula names containing "China" so they never false-match China mainland
    t = re.sub(r'\bSouth\s+China\s+Sea\b', ' _SCS_ ', t, flags=re.I)
    t = re.sub(r'\bEast\s+China\s+Sea\b', ' _ECS_ ', t, flags=re.I)
    t = re.sub(r'\bIndo-?china\b', ' _INDOCHINA_ ', t, flags=re.I)
    return t


# China Mainland (cn)
_CN_EXPLICIT_RE = re.compile(
    r'\b(?:'
    r'China|Chinese|Tibet|Tibetan|Xizang|Xinjiang|Qinghai|Sichuan|Yunnan|Guizhou|Guangxi|Guangdong|'
    r'Fujian|Zhejiang|Jiangsu|Anhui|Jiangxi|Hunan|Hubei|Henan|Hebei|Shandong|Shanxi|Shaanxi|Gansu|'
    r'Ningxia|Liaoning|Jilin|Heilongjiang|Manchuria|Hainan|Hong\s+Kong|Macau|Macao|'
    r'Inner\s+Mongolia|Nei\s+Mongol|Tian\s+Shan|Kunlun|Qilian|Qinling|Altai|Altay|Tarim|Taklamakan|'
    r'Yangtze|Yellow\s+Sea|Bohai|Ussuri(?:land)?|Amur(?:land)?|Dauria|'
    r'East\s+Asia|e\s+Asia|e,\s*se\s+Asia|e,\s*s\s+Asia|s,\s*e\s+Asia|c,\s*e\s+Asia|n,\s*e\s+Asia|'
    r'(?:c|n|s),\s*(?:c|s|e),\s*e\s+Asia|'
    r'Europe,\s+Asia'
    r')\b',
    re.I,
)
_CN_TRANS_ASIAN_RE = re.compile(
    r'\b(?:Europe|Finland|Scandinavia|Russia|Siberia|Kazakhstan|Mongolia|Himalayas|Nepal)\b'
    r'[^;():]{0,55}\bto\b[^;():]{0,40}\b'
    r'(?:Japan|Korea|Korean|Taiwan|Vietnam|_INDOCHINA_|se\s+Asia|East\s+Asia|e\s+Asia|Sakhalin|Amur|Ussuri|Primorye)\b'
    r'|\bIndia\b[^;():]{0,30}\bto\b[^;():]{0,25}\b(?:Japan|Korea|Korean|Taiwan)\b',
    re.I,
)
_CN_HIMALAYA_EAST_RE = re.compile(r'\b(?:e|c,\s*e|ne)\s+Himalayas\b', re.I)
# Continental East/NE Palearctic breeders (deliberately excludes Japan/Korea island endemics!)
_E_PAL_BREED_RE = re.compile(
    r'\b(?:'
    r'(?:e|ne|se|ec|sc|nc)\s+(?:Siberia|Russia|Palearctic|Asia|Mongolia)|'
    r'Siberia|Mongolia|Transbaikal|Baikal|Yakutia|Sakhalin|Kamchatka|Okhotsk|Amur|Ussuri|Manchuria'
    r')\b',
    re.I,
)
_W_SIB_RE = re.compile(r'\bw\s+Siberia\b', re.I)
# Continental EAAF wintering zones (deliberately excludes Japan/Korea-only coastal seabirds)
_EAAF_WINTER_RE = re.compile(
    r'\b(?:'
    r'OR|se\s+Asia|e\s+Asia|East\s+Asia|_INDOCHINA_|Thailand|Myanmar|Burma|Vietnam|Laos|Cambodia|'
    r'Philippines|Indonesia|Sunda|Borneo|Malay|Taiwan|Australia|AU|New\s+Guinea|e\s+IO|w\s+PO|China'
    r')\b',
    re.I,
)
_WORLDWIDE_RE = re.compile(r'\b(?:worldwide|cosmopolitan)\b', re.I)
_PELAGIC_ONLY_L = {'AO', 'PO', 'IO', 'SO', 'TrO', 'AN', 'NO'}
_PELAGIC_GENERA = {'Ardenna', 'Puffinus', 'Calonectris', 'Oceanites', 'Oceanodroma', 'Hydrobates', 'Procellaria', 'Pterodroma', 'Diomedea', 'Thalassarche', 'Phoebastria'}

# Taiwan (tw)
_TW_EXPLICIT_RE = re.compile(
    r'\b(?:Taiwan|Formosa|Lanyu|Orchid\s+I\.?|Kinmen|Matsu|East\s+Asia|e\s+Asia|e,\s*se\s+Asia|e,\s*s\s+Asia|s,\s*e\s+Asia)\b',
    re.I,
)
_TW_FLYWAY_WINTER_RE = re.compile(
    r'\b(?:Philippines|Indonesia|Sunda|Borneo|Australia|AU|New\s+Guinea|w\s+PO|_SCS_|_ECS_|se\s+Asia|OR)\b',
    re.I,
)

# Japan (jp)
_JP_EXPLICIT_RE = re.compile(
    r'\b(?:Japan|Japanese|Hokkaido|Honshu|Shikoku|Kyushu|Ryukyu|Nansei|Okinawa|Izu|Ogasawara|Bonin|'
    r'Amami|Yaeyama|Daito|Tsushima|Osumi|Tokara|Sado|East\s+Asia|e\s+Asia|e,\s*se\s+Asia|e,\s*s\s+Asia|s,\s*e\s+Asia)\b',
    re.I,
)

# Korea (kr)
_KR_EXPLICIT_RE = re.compile(
    r'\b(?:Korea|Korean|Jeju|Cheju|Songdo|Yellow\s+Sea|East\s+Asia|e\s+Asia|e,\s*se\s+Asia|e,\s*s\s+Asia|s,\s*e\s+Asia)\b',
    re.I,
)

# Southeast Asia (sea)
_SEA_RE = re.compile(
    r'\b(?:'
    r'Southeast\s+Asia|se\s+Asia|e,\s*se\s+Asia|s,\s*se\s+Asia|_INDOCHINA_|'
    r'Myanmar|Burma|Thailand|Thai|Laos|Lao|Cambodia|Vietnam|Vietnamese|Tonkin|Annam|Cochinchina|'
    r'Malay|Malaysia|Malacca|Singapore|Brunei|Borneo|Sabah|Sarawak|Kalimantan|'
    r'Sumatra|Java|Javan|Bali|Lombok|Sumbawa|Flores|Timor|Sulawesi|Celebes|Moluccas|Maluku|Halmahera|Seram|Buru|'
    r'Indonesia|Indonesian|Sunda|Sundas|Wallacea|Nusa\s+Tenggara|Bangka|Belitung|Mentawai|Nias|Simeulue|'
    r'Philippines|Philippine|Luzon|Mindanao|Palawan|Visayas|Negros|Panay|Cebu|Bohol|Samar|Leyte|Mindoro|Sulu|Batanes|'
    r'Christmas\s+I\.?|Andaman\s+Sea|Gulf\s+of\s+Thailand|_SCS_|Tenasserim'
    r')\b',
    re.I,
)

# South Asia (sa)
_SA_RE = re.compile(
    r'\b(?:'
    r'South\s+Asia|s\s+Asia|s,\s*se\s+Asia|s,\s*e\s+Asia|e,\s*s\s+Asia|'
    r'India|Indian|Pakistan|Nepal|Bhutan|Bangladesh|Sri\s+Lanka|Ceylon|Maldives|Lakshadweep|'
    r'Himalaya|Himalayas|Himalayan|Kashmir|Ladakh|Sikkim|Assam|Arunachal|Manipur|Nagaland|Mizoram|'
    r'Meghalaya|Bengal|Punjab|Rajasthan|Gujarat|Ghats|Deccan|Andaman|Nicobar|Indus|Ganges'
    r')\b',
    re.I,
)

# Middle East / West Asia (me)
_ME_RE = re.compile(
    r'\b(?:'
    r'Middle\s+East|sw\s+Asia|Arabia|Arabian|Saudi|Yemen|Oman|UAE|Emirates|Qatar|Bahrain|Kuwait|'
    r'Iraq|Iran|Iranian|Persia|Persian|Zagros|Syria|Jordan|Lebanon|Israel|Palestine|Sinai|Levant|'
    r'Turkey|Turkish|Anatolia|Asia\s+Minor|Cyprus|Socotra|Caucasus|Transcaucasia|Armenia|Azerbaijan|Georgia|'
    r'Red\s+Sea|Gulf\s+of\s+Aden'
    r')\b',
    re.I,
)

# Central Asia (ca)
_CA_RE = re.compile(
    r'\b(?:'
    r'Central\s+Asia|c\s+Asia|Kazakhstan|Uzbekistan|Turkmenistan|Kyrgyzstan|Tajikistan|Afghanistan|'
    r'Pamir|Pamirs|Tian\s+Shan|Aral|Caspian|Transcaspia|Turkestan|Kopet\s+Dag|Hindu\s+Kush|Mongolia'
    r')\b',
    re.I,
)

# Europe (eu)
_EU_RE = re.compile(
    r'\b(?:'
    r'Europe|European|Britain|British|Britain|Ireland|Scotland|Wales|England|UK|'
    r'Scandinavia|Norway|Norwegian|Sweden|Swedish|Finland|Finnish|Denmark|Iceland|Faroe|Svalbard|'
    r'France|French|Spain|Spanish|Portugal|Portuguese|Iberia|Iberian|Italy|Italian|Corsica|Sardinia|Sicily|Balearic|'
    r'Germany|German|Netherlands|Belgium|Luxembourg|Switzerland|Alps|Alpine|Austria|Poland|Czech|Slovakia|Hungary|'
    r'Romania|Bulgaria|Greece|Greek|Crete|Balkans|Balkan|Croatia|Serbia|Slovenia|Albania|Ukraine|Belarus|'
    r'Baltic|Estonia|Latvia|Lithuania|Ural|Urals|Fennoscandia|w\s+Russia|w\s+Palearctic|w\s+Eurasia|n\s+Eurasia|Eurasia|Mediterranean'
    r')\b',
    re.I,
)

# Africa (af)
_AF_RE = re.compile(
    r'\b(?:'
    r'Africa|African|Sub-Saharan|Sahara|Sahel|Maghreb|Morocco|Algeria|Tunisia|Libya|Egypt|'
    r'Sudan|Ethiopia|Eritrea|Djibouti|Somalia|Kenya|Tanzania|Uganda|Rwanda|Burundi|'
    r'Congo|DRC|Gabon|Cameroon|Nigeria|Ghana|Ivory\s+Coast|Senegal|Gambia|Guinea|Mali|Niger|Chad|Mauritania|'
    r'Angola|Zambia|Zimbabwe|Malawi|Mozambique|Namibia|Botswana|South\s+Africa|Lesotho|Eswatini|'
    r'Madagascar|Malagasy|Comoros|Seychelles|Mauritius|Reunion|Mascarene|Canary|Madeira|Cape\s+Verde|Sao\s+Tome|Bioko|Zanzibar'
    r')\b',
    re.I,
)

# North & Central America / Caribbean (na)
_NA_RE = re.compile(
    r'\b(?:'
    r'North\s+America|Central\s+America|Middle\s+America|Caribbean|West\s+Indies|Antilles|'
    r'USA|United\s+States|Canada|Canadian|Alaska|Aleutian|Greenland|Mexico|Mexican|Baja|Yucatan|'
    r'Guatemala|Belize|Honduras|El\s+Salvador|Nicaragua|Costa\s+Rica|Panama|'
    r'Cuba|Jamaica|Hispaniola|Haiti|Dominican|Puerto\s+Rico|Bahamas|Bermuda|Cayman|Baffin|Ellesmere|'
    r'California|Texas|Florida|Arizona|Virginia|New\s+York|Appalachian|Rocky\s+Mts|Nearctic|Holarctic|Americas'
    r')\b',
    re.I,
)

# South America (sam)
_SAM_RE = re.compile(
    r'\b(?:'
    r'South\s+America|Andes|Andean|Amazon|Amazonia|Patagonia|Pampas|Pantanal|Guianas|Orinoco|'
    r'Brazil|Brazilian|Argentina|Chile|Chilean|Colombia|Colombian|Peru|Peruvian|Ecuador|Ecuadorian|'
    r'Bolivia|Venezuela|Guyana|Suriname|Paraguay|Uruguay|Galapagos|Falkland|Tierra\s+del\s+Fuego|Trinidad|Tobago|Neotropics|Americas'
    r')\b',
    re.I,
)

# Oceania / Australasia (oc)
_OC_RE = re.compile(
    r'\b(?:'
    r'Australia|Australian|Australasia|Tasmania|New\s+Zealand|Chatham|Auckland\s+Is|Macquarie|'
    r'New\s+Guinea|Papua|Papuan|Bismarck|New\s+Britain|New\s+Ireland|Solomon|Vanuatu|New\s+Caledonia|Fiji|'
    r'Samoa|Tonga|Tahiti|Marquesas|Society\s+Is|Tuamotu|Cook\s+Is|Palau|Mariana|Guam|Micronesia|Melanesia|Polynesia|Hawaii|Hawaiian|Oceania'
    r')\b',
    re.I,
)

# Antarctica / Subantarctic (an)
_AN_RE = re.compile(
    r'\b(?:Antarctica|Antarctic|Subantarctic|Ross\s+Sea|South\s+Georgia|South\s+Shetland|South\s+Orkney|Kerguelen|Crozet|Heard\s+I|Southern\s+Ocean)\b',
    re.I,
)


def iter_xlsx_rows(path: Path):
    """Stream rows from sheet1 of an .xlsx file using Python stdlib only."""
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    col_re = re.compile(r'^([A-Z]+)')

    def col_idx(col: str) -> int:
        idx = 0
        for ch in col:
            idx = idx * 26 + (ord(ch) - 64)
        return idx - 1

    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in root.findall('s:si', ns):
                shared.append(
                    ''.join(t.text or '' for t in si.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t'))
                )
        with zf.open('xl/worksheets/sheet1.xml') as fh:
            for _event, elem in ET.iterparse(fh, events=('end',)):
                if elem.tag == '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row':
                    vals: dict[int, str] = {}
                    for c in elem:
                        ref = c.attrib.get('r', '')
                        m = col_re.match(ref)
                        if not m:
                            continue
                        ci = col_idx(m.group(1))
                        t = c.attrib.get('t')
                        v_el = c.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                        if t == 's' and v_el is not None and v_el.text:
                            vals[ci] = shared[int(v_el.text)]
                        elif t == 'inlineStr':
                            vals[ci] = ''.join(
                                x.text or '' for x in c.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t')
                            )
                        elif v_el is not None and v_el.text:
                            vals[ci] = v_el.text
                    yield vals
                    elem.clear()


def parse_ioc_species(xlsx_path: Path) -> list[dict[str, Any]]:
    species_list: list[dict[str, Any]] = []
    cur_genus = ''
    cur: dict[str, Any] | None = None
    for i, row in enumerate(iter_xlsx_rows(xlsx_path)):
        if i < 4:
            continue
        genus = str(row.get(5, '') or '').strip()
        sp = str(row.get(6, '') or '').strip()
        ssp = str(row.get(7, '') or '').strip()
        en = str(row.get(10, '') or '').strip()
        L = str(row.get(11, '') or '').strip()
        M = str(row.get(12, '') or '').strip()
        N = str(row.get(13, '') or '').strip()
        if genus:
            cur_genus = genus
        if sp:
            cur = {'sci': f'{cur_genus} {sp}', 'genus': cur_genus, 'en': en, 'L': L, 'M': M, 'N': N, 'ssp': []}
            species_list.append(cur)
        elif ssp and cur is not None:
            cur['ssp'].append((ssp, M, N))
    return species_list


def classify_species_realms(entry: dict[str, Any]) -> set[str]:
    sci = entry['sci']
    if sci in MONO_REALM_OVERRIDES:
        return set(MONO_REALM_OVERRIDES[sci])

    L_raw = entry['L']
    L_codes = {x.strip() for x in re.split(r'[,;/\s]+', L_raw) if x.strip()}
    m_all = _clean_range_text(' ; '.join([entry['M']] + [m for _, m, _ in entry['ssp'] if m]))
    n_all = _clean_range_text(' ; '.join([entry['N']] + [n for _, _, n in entry['ssp'] if n]))
    both = f'{m_all} ; {n_all}'

    realms: set[str] = set()

    # 1. Non-East-Asian major realms from IOC coarse codes L (strictly non-ambiguous ones)
    if 'AF' in L_codes:
        realms.add('af')
    if 'NA' in L_codes or 'MA' in L_codes:
        realms.add('na')
    if 'SA' in L_codes:
        realms.add('sam')
    if 'AU' in L_codes:
        realms.add('oc')
    if 'AN' in L_codes:
        realms.add('an')

    # 2. Textual matching for all non-East-Asia realms (captures winterings & regional splits)
    if _SEA_RE.search(both):
        realms.add('sea')
    if _SA_RE.search(both):
        realms.add('sa')
    if _ME_RE.search(both):
        realms.add('me')
    if _CA_RE.search(both):
        realms.add('ca')
    if _EU_RE.search(both):
        realms.add('eu')
    if _AF_RE.search(both) or re.search(r'\bAF\b', n_all):
        realms.add('af')
    if _NA_RE.search(both) or re.search(r'\b(?:NA|MA)\b', n_all):
        realms.add('na')
    if _SAM_RE.search(both) or re.search(r'\bSA\b', n_all):
        realms.add('sam')
    if _OC_RE.search(both) or re.search(r'\bAU\b', n_all):
        realms.add('oc')
    if _AN_RE.search(both) or re.search(r'\bAN\b', n_all):
        realms.add('an')

    # 3. Strict China Mainland (cn) — NEVER uses blanket PAL or OR fallbacks!
    is_eaaf_migrant = False
    if _E_PAL_BREED_RE.search(m_all) and _EAAF_WINTER_RE.search(n_all):
        m_no_wsib = _W_SIB_RE.sub(' ', m_all)
        if _E_PAL_BREED_RE.search(m_no_wsib):
            is_eaaf_migrant = True

    is_true_worldwide = (
        (_WORLDWIDE_RE.search(L_raw) or _WORLDWIDE_RE.search(both))
        and not (L_codes and L_codes <= _PELAGIC_ONLY_L)
        and entry['genus'] not in _PELAGIC_GENERA
    )

    # Pan-Palearctic widespread polytypic species (e.g. Aquila chrysaetos) spanning Europe/C Asia AND NE Asia/Korea/Japan
    is_pan_palearctic = (
        'PAL' in L_codes
        and 'widespread' in entry['M'].lower()
        and bool(entry['ssp'])
        and ('eu' in realms or 'ca' in realms)
        and bool(re.search(r'\b(?:ne\s+Asia|e\s+Siberia|Japan|Korean?\s+Pen\.?|Korea)\b', m_all, re.I))
    )

    if sci not in CN_EXPLICIT_DENY:
        if (
            _CN_EXPLICIT_RE.search(both)
            or _CN_TRANS_ASIAN_RE.search(both)
            or _CN_HIMALAYA_EAST_RE.search(m_all)
            or is_eaaf_migrant
            or is_true_worldwide
            or is_pan_palearctic
        ):
            realms.add('cn')

    # 4. Separate Taiwan (tw), Japan (jp), Korea (kr)
    if _TW_EXPLICIT_RE.search(both) or is_true_worldwide:
        realms.add('tw')
    elif is_eaaf_migrant and _TW_FLYWAY_WINTER_RE.search(n_all):
        realms.add('tw')

    if _JP_EXPLICIT_RE.search(both) or is_true_worldwide:
        realms.add('jp')
    elif is_eaaf_migrant and re.search(r'\b(?:Japan|Korea|Sakhalin|Kamchatka|Okhotsk|Amur|Ussuri|e\s+Siberia|ne\s+Siberia|ne\s+Palearctic)\b', m_all, re.I):
        realms.add('jp')

    if _KR_EXPLICIT_RE.search(both) or is_true_worldwide:
        realms.add('kr')
    elif is_eaaf_migrant and re.search(r'\b(?:Amur|Ussuri|Manchuria|ne\s+China|e\s+Siberia|se\s+Siberia|ne\s+Siberia|Mongolia|Sakhalin)\b', m_all, re.I):
        realms.add('kr')

    # 5. Fallback ONLY for non-East-Asia species whose L code gave no specific sub-region text
    if not realms:
        if 'OR' in L_codes:
            # Bare OR species without explicit China/Taiwan text belong to S/SE Asia, NEVER cn!
            realms.update({'sa', 'sea'})
        elif 'PAL' in L_codes:
            realms.add('eu')

    return realms


def format_codes(codes: set[str]) -> str:
    return ','.join(c for c in REALM_ORDER if c in codes)


def build(xlsx_path: Path, out_path: Path = OUT_PATH) -> dict[str, str]:
    ioc_species = parse_ioc_species(xlsx_path)
    result: dict[str, str] = {}
    en_to_codes: dict[str, set[str]] = {}
    sci_to_codes: dict[str, set[str]] = {}

    for entry in ioc_species:
        codes = classify_species_realms(entry)
        if not codes:
            continue
        sci = entry['sci']
        sci_to_codes[sci.casefold()] = codes
        result[sci] = format_codes(codes)
        if entry['en']:
            en_to_codes[normalize(entry['en'])] = codes

    # Cross-map OpenFauna bird taxonomy entries (synonyms, genus splits, lumps like Parus minor)
    synonym_added = 0
    for bird in bird_taxonomy():
        sci = bird['scientific']
        key = sci.casefold()
        if key in sci_to_codes:
            continue
        codes: set[str] | None = None
        if sci in OPENFAUNA_SYNONYM_MAP:
            target_sci, explicit_codes = OPENFAUNA_SYNONYM_MAP[sci]
            if explicit_codes is not None:
                codes = set(explicit_codes)
            elif target_sci and target_sci.casefold() in sci_to_codes:
                codes = set(sci_to_codes[target_sci.casefold()])
        if codes is None and bird.get('en'):
            matched = en_to_codes.get(normalize(bird['en']))
            if matched:
                codes = set(matched)
        if codes:
            result[sci] = format_codes(codes)
            sci_to_codes[key] = codes
            synonym_added += 1

    ordered = dict(sorted(result.items(), key=lambda kv: kv[0]))
    out_path.write_text(json.dumps(ordered, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')

    counts = Counter()
    for val in ordered.values():
        for code in val.split(','):
            counts[code] += 1
    print(f'Wrote {len(ordered)} species ranges (+{synonym_added} OpenFauna synonyms) -> {out_path}')
    for code in REALM_ORDER:
        print(f'  {code:4s}: {counts[code]:5d}')
    return ordered


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python3 scripts/build_species_ranges.py /path/to/ioc152.xlsx', file=sys.stderr)
        sys.exit(2)
    build(Path(sys.argv[1]))
