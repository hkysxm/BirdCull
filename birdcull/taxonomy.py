"""Offline bilingual bird taxonomy derived from OpenFauna (see data/ATTRIBUTION.md).

Fixes two critical gaps in the raw OpenFauna dump:
1. Recovers ~1,540 valid bird species whose GBIF ``class`` field was empty
   (including entire common genera such as *Passer* sparrows, *Pica* magpies,
   *Acrocephalus* reed warblers, *Aegypius* vultures, *Alcippe* fulvettas, etc.)
   and corrects known mislabelled Aves entries (e.g. *Agricola* flycatchers).
2. Avoids displaying ASCII English fallback strings as fake Chinese names when
   ``zh == en`` or ``zh`` contains no CJK characters.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_BINOMIAL_RE = re.compile(r'^[A-Z][a-z]+ [a-z-]+$')
_CJK_RE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]')

# Known OpenFauna Aves entries mistakenly tagged with a non-Aves class
_FORCE_AVES_SCIENTIFIC = {
    'Agricola infuscatus',
    'Agricola pallidus',
}

# Bird Chinese character cues used strictly to recover empty-class bird records
_BIRD_ZH_CHARS = set(
    '鸟雀鹰雕鹫隼鸮鸱鹤鹭鹳鹮鸭雁鹅鸥鹬鸻雉鸡鹑鸽鸠鹃鹦翠莺鸫鹟鸲鹛鸦鹊椋鹀鹨燕'
    '伯劳卷尾鹎䴓鹪鹩鸺鹂鹄鹇鹈鹉鹌鹏鹕鹗鹘鹚鹜鹞鹡鹧鹱䳭䴙䴘鸨鸵凤鸾鸿鸢鸳鸯鸬'
    '鹲鸧鸼鹁鹆鹋鹍鹐鹒鹓鹔鹖鹙鹝鹢鹥鹯鹴鴷鴗䴕鵖鵙鵐'
)
_BIRD_ZH_SUBSTRS = ('百灵', '信天翁', '骨顶', '夜鹰', '水鸡', '秧鸡', '苦恶', '山椒', '太阳鸟', '绣眼')

# Bird English word cues for empty-class recovery
_BIRD_EN_WORDS = {
    'warbler', 'sparrow', 'magpie', 'vulture', 'partridge', 'auklet', 'fulvetta',
    'thornbill', 'spinebill', 'hornbill', 'thrasher', 'crake', 'crane', 'duck',
    'goose', 'swan', 'eagle', 'hawk', 'owl', 'falcon', 'gull', 'tern', 'plover',
    'sandpiper', 'heron', 'egret', 'ibis', 'stork', 'swift', 'swallow', 'martin',
    'lark', 'pipit', 'wagtail', 'bulbul', 'robin', 'thrush', 'chat', 'wheatear',
    'flycatcher', 'babbler', 'tit', 'nuthatch', 'treecreeper', 'sunbird',
    'flowerpecker', 'shrike', 'drongo', 'oriole', 'crow', 'raven', 'jay',
    'starling', 'myna', 'weaver', 'finch', 'bunting', 'tanager', 'cardinal',
    'grosbeak', 'woodpecker', 'kingfisher', 'roller', 'hoopoe', 'cuckoo',
    'pigeon', 'dove', 'parrot', 'parakeet', 'cockatoo', 'macaw', 'lory',
    'lorikeet', 'hummingbird', 'toucan', 'barbet', 'jacamar', 'puffbird',
    'antbird', 'antthrush', 'antpitta', 'antshrike', 'antwren', 'ovenbird',
    'tyrant', 'manakin', 'cotinga', 'pitta', 'broadbill', 'wren', 'gnatcatcher',
    'kinglet', 'vireo', 'honeyeater', 'pardalote', 'fairywren', 'scrubwren',
    'gerygone', 'whistler', 'fantail', 'monarch', 'woodswallow', 'butcherbird',
    'currawong', 'bowerbird', 'riflebird', 'petrel', 'shearwater', 'albatross',
    'booby', 'gannet', 'cormorant', 'shag', 'pelican', 'frigatebird', 'tropicbird',
    'grebe', 'loon', 'diver', 'penguin', 'rail', 'coot', 'gallinule', 'moorhen',
    'bustard', 'pheasant', 'grouse', 'quail', 'francolin', 'spurfowl', 'tinamou',
    'curassow', 'guan', 'chachalaca', 'megapode', 'nightjar', 'frogmouth', 'potoo',
    'trogon', 'quetzal', 'motmot', 'tody', 'snipe', 'curlew', 'godwit', 'avocet',
    'stilt', 'oystercatcher', 'lapwing', 'jacana', 'skua', 'jaeger', 'puffin',
    'murre', 'guillemot', 'skimmer', 'flamingo', 'kite', 'harrier', 'buzzard',
    'osprey', 'caracara', 'kestrel', 'merlin', 'hobby', 'scops', 'owlet',
    'boobook', 'turaco', 'coucal', 'malkoha', 'ani', 'roadrunner', 'accentor',
    'dipper', 'waxwing', 'redstart', 'nightingale', 'bluethroat', 'stonechat',
    'bushchat', 'whinchat', 'forktail', 'shama', 'niltava', 'minivet',
    'cuckooshrike', 'triller', 'iora', 'leafbird', 'sibia', 'yuhina', 'minla',
    'laughingthrush', 'parrotbill', 'prinia', 'cisticola', 'tailorbird', 'tesia',
    'grassbird', 'chiffchaff', 'whitethroat', 'blackcap', 'goldcrest', 'firecrest',
    'chough', 'nutcracker', 'treepie', 'grackle', 'cowbird', 'blackbird',
    'meadowlark', 'troupial', 'cacique', 'oropendola', 'seedeater', 'grassquit',
    'flowerpiercer', 'euphonia', 'chlorophonia', 'dacnis', 'honeycreeper',
    'saltator', 'brushfinch', 'towhee', 'junco', 'longspur', 'crossbill', 'siskin',
    'goldfinch', 'redpoll', 'canary', 'serin', 'rosefinch', 'bullfinch',
    'hawfinch', 'munia', 'mannikin', 'waxbill', 'avadavat', 'firefinch', 'whydah',
    'indigobird', 'widowbird', 'bishop', 'quelea', 'petronia', 'snowfinch',
    'dunnock', 'vanga', 'moa', 'kiwi', 'ostrich', 'emu', 'rhea', 'cassowary',
    'bird', 'fowl', 'hen', 'cock', 'teal', 'wigeon', 'pintail', 'pochard',
    'scoter', 'merganser', 'smew', 'gadwall', 'shoveler', 'mallard', 'sora',
    'turnstone', 'knot', 'sanderling', 'dunlin', 'ruff', 'stint', 'phalarope',
    'greenshank', 'redshank', 'whimbrel', 'woodcock', 'kittiwake', 'noddy',
    'fulmar', 'prion', 'goshawk', 'sparrowhawk', 'shikra', 'besra', 'baza',
    'murrelet', 'razorbill', 'dovekie', 'dotterel', 'killdeer', 'pratincole',
    'courser', 'florican', 'korhaan', 'buttonquail', 'limpkin', 'finfoot',
    'sungrebe', 'sunbittern', 'kagu', 'seriema', 'hoatzin', 'mousebird',
    'woodhoopoe', 'scimitarbill', 'toucanet', 'aracari', 'honeyguide', 'wryneck',
    'piculet', 'sapsucker', 'flicker', 'woodcreeper', 'spinetail', 'gnateater',
    'tapaculo', 'becard', 'tityra', 'pewee', 'phoebe', 'kingbird', 'kiskadee',
    'elaenia', 'flatbill', 'scrubbird', 'lyrebird', 'catbird', 'whiteface',
    'wattlebird', 'friarbird', 'miner', 'bellbird', 'logrunner', 'whipbird',
    'wedgebill', 'sittella', 'shrikethrush', 'pitohui', 'berrypecker',
    'helmetshrike', 'bushshrike', 'boubou', 'gonolek', 'tchagra', 'puffback',
    'batis', 'brubru', 'manucode', 'astrapia', 'parotia', 'sicklebill',
    'chickadee', 'titmouse', 'verdin', 'bushtit', 'greenbul', 'brownbul',
    'leaflove', 'bristlebill', 'crombec', 'hylia', 'apalis', 'camaroptera',
    'eremomela', 'liocichla', 'wallcreeper', 'mockingbird', 'oxpecker', 'bluebird',
    'solitaire', 'spiderhunter', 'chaffinch', 'brambling', 'greenfinch', 'linnet',
    'waterthrush', 'yellowthroat', 'parula', 'bobolink', 'shelduck', 'goosander',
    'capercaillie', 'ptarmigan', 'monal', 'tragopan', 'peafowl', 'peacock',
    'guineafowl', 'chukar', 'snowcock', 'koel', 'kakapo', 'kea', 'kaka',
    'cockatiel', 'budgerigar', 'lovebird', 'rosella', 'conure', 'amazon', 'galah',
    'corella', 'eclectus', 'kookaburra', 'nunbird', 'eider', 'scaup', 'goldeneye',
    'bufflehead', 'garganey',
}

_NON_BIRD_EN_WORDS = {
    'frog', 'toad', 'bat', 'monkey', 'mouse', 'rat', 'deer', 'fox', 'wolf',
    'dog', 'cat', 'bear', 'whale', 'dolphin', 'seal', 'snake', 'rattlesnake', 'lizard',
    'turtle', 'fish', 'shark', 'cricket', 'katydid', 'cicada', 'beetle',
    'spider', 'antelope', 'lemur', 'squirrel', 'rabbit', 'hare', 'pika',
    'alligator', 'crocodile', 'salamander', 'newt', 'gibbon', 'macaque',
    'moth', 'butterfly', 'wasp', 'bee', 'mosquito', 'grasshopper', 'locust',
    'skunk', 'marmoset', 'capuchin', 'armadillo', 'bandicoot', 'weasel',
    'chipmunk', 'mongoose', 'possum', 'gecko', 'gazelle', 'paca', 'margay',
    'rousette', 'massasauga',
}
_NON_BIRD_ZH_CHARS = set('猴蛇鼠猫鼬蝠貂羚虎狸狳獴鹿鲸鲨蛙龟蛛蚁蜂蛾蝶')

# Common dataset label typos & spelling aliases (e.g. Birds-526 / Kaggle / IOC variants)
_ALIASES = {
    'greyparrot': 'Psittacus erithacus',
    'africangreyparrot': 'Psittacus erithacus',
    'europeanrobin': 'Erithacus rubecula',
    'eurasianmagpie': 'Pica pica',
    'eurasiantreesparrow': 'Passer montanus',
    'treesparrow': 'Passer montanus',
    'rockdove': 'Columba livia',
    'rockpigeon': 'Columba livia',
    'westernbarnowl': 'Tyto alba',
    'imperialcormorant': 'Leucocarbo atriceps',
    'easternwarblingvireo': 'Vireo gilvus',
}

_CORRECTIONS = {
    'GROVED BILLED ANI': 'Groove-billed Ani',
    'EASTERN WIP POOR WILL': 'Eastern Whip-poor-will',
    'VERMILION FLYCATHER': 'Vermilion Flycatcher',
    'ASIAN OPENBILL STORK': 'Asian Openbill',
    'SPOON BILED SANDPIPER': 'Spoon-billed Sandpiper',
    'DOUBLE BRESTED CORMARANT': 'Double-crested Cormorant',
    'LILAC ROLLER': 'Lilac-breasted Roller',
    'ASIAN CRESTED IBIS': 'Crested Ibis',
    'IWI': 'Iiwi',
    'EARED PITA': 'Eared Pitta',
    'WALL CREAPER': 'Wallcreeper',
    'BROWN CREPPER': 'Brown Creeper',
    'BLUE COAU': 'Blue Coua',
    'CHUKAR PARTRIDGE': 'Chukar',
    'PARAKETT AUKLET': 'Parakeet Auklet',
    'FIRE TAILLED MYZORNIS': 'Fire-tailed Myzornis',
    'MANDRIN DUCK': 'Mandarin Duck',
    'BALI STARLING': 'Bali Myna',
    'BUSH TURKEY': 'Australian Brushturkey',
    'ROUGH LEG BUZZARD': 'Rough-legged Buzzard',
    'STRIPPED MANAKIN': 'Striped Manakin',
    'RED WISKERED BULBUL': 'Red-whiskered Bulbul',
    'TAIWAN MAGPIE': 'Taiwan Blue Magpie',
    'WHITE TAILED TROPIC': 'White-tailed Tropicbird',
    'TRUMPTER SWAN': 'Trumpeter Swan',
    'BRANDT CORMARANT': "Brandt's Cormorant",
    'EASTERN TOWEE': 'Eastern Towhee',
    'ASIAN DOLLARD BIRD': 'Oriental Dollarbird',
    'TASMANIAN HEN': 'Tasmanian Nativehen',
    'BLACKBURNIAM WARBLER': 'Blackburnian Warbler',
    'RUDY KINGFISHER': 'Ruddy Kingfisher',
    'BROWN NOODY': 'Brown Noddy',
    'GREATOR SAGE GROUSE': 'Greater Sage-Grouse',
    'CURL CRESTED ARACURI': 'Curl-crested Aracari',
    'ALBERTS TOWHEE': "Abert's Towhee",
    'PARAKETT  AUKLET': 'Parakeet Auklet',
    'ROSE BREASTED COCKATOO': 'Galah',
    'CHESTNET BELLIED EUPHONIA': 'Chestnut-bellied Euphonia',
    'IMPERIAL SHAQ': 'Imperial Shag',
    'GOLD WING WARBLER': 'Golden-winged Warbler',
    'SAMATRAN THRUSH': 'Sumatran Thrush',
    'VENEZUELIAN TROUPIAL': 'Venezuelan Troupial',
    'RUFUOS MOTMOT': 'Rufous Motmot',
    'ORANGE BRESTED BUNTING': 'Orange-breasted Bunting',
    'MALLARD DUCK': 'Mallard',
    'BLONDE CRESTED WOODPECKER': 'Blond-crested Woodpecker',
    'INDIAN BUSTARD': 'Great Indian Bustard',
    'BLACK TAIL CRAKE': 'Black-tailed Crake',
    'CRESTED WOOD PARTRIDGE': 'Crested Partridge',
}

# Mapping from location.py realm names to compact codes stored in data/species_ranges.json
_REALM_NAME_TO_CODE: dict[str, tuple[str, ...]] = {
    'east_asia': ('cn',),       # Strict China Mainland / HK / MO (never leaks Japan/Taiwan/Middle East!)
    'china': ('cn',),
    'taiwan': ('tw',),          # Taiwan (endemics + shared mainland & migratory species occurring in Taiwan)
    'japan': ('jp',),           # Japan (Japan/Ryukyu/Izu endemics + shared species occurring in Japan)
    'korea': ('kr',),           # Korean Peninsula residents & migrants
    'east_asia_other': ('cn', 'jp', 'kr'),  # Generic "东亚（日韩等）" when no specific country chosen
    'southeast_asia': ('sea',),
    'south_asia': ('sa',),
    'middle_east': ('me',),
    'central_asia': ('ca',),
    'europe': ('eu',),
    'africa': ('af',),
    'north_america': ('na',),
    'south_america': ('sam',),
    'oceania': ('oc',),
    'antarctica': ('an',),
    # Also accept compact codes directly ('ea' kept as alias for 'cn')
    'cn': ('cn',),
    'ea': ('cn',),
    'tw': ('tw',),
    'jp': ('jp',),
    'kr': ('kr',),
    'sea': ('sea',),
    'sa': ('sa',),
    'me': ('me',),
    'ca': ('ca',),
    'eu': ('eu',),
    'af': ('af',),
    'na': ('na',),
    'sam': ('sam',),
    'oc': ('oc',),
    'an': ('an',),
}


def normalize(text: str) -> str:
    return re.sub(r'[^a-z0-9]', '', text.casefold().replace('grey', 'gray'))


def clean_zh(zh: str, en: str = '', scientific: str = '') -> str:
    """Return valid Chinese name or empty string if the dump copied English/Latin into zh."""
    zh = (zh or '').strip()
    if not zh:
        return ''
    if zh == en or zh == scientific:
        return ''
    if not _CJK_RE.search(zh):
        return ''
    return zh


@lru_cache(maxsize=1)
def taxonomy() -> list[dict[str, Any]]:
    data_dir = Path(__file__).parent / 'data'
    items: list[dict[str, Any]] = []
    for path in sorted(data_dir.glob('names-*.json')):
        items.extend(json.loads(path.read_text('utf-8')))
    return items


@lru_cache(maxsize=1)
def species_ranges() -> dict[str, frozenset[str]]:
    """Species-level biogeographic realm lookup derived from IOC World Bird List v15.2.

    Unlike coarse genus-level lists (which falsely mark North American *Anas diazi*
    or Hawaiian *Anas wyvilliana* as local to East Asia simply because *Anas* is a
    cosmopolitan genus), this table resolves geographic range per exact species.
    """
    path = Path(__file__).parent / 'data' / 'species_ranges.json'
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text('utf-8'))
    return {
        str(sci).casefold(): frozenset(c.strip() for c in str(codes).split(',') if c.strip())
        for sci, codes in raw.items()
    }


def species_realms(scientific: str) -> frozenset[str]:
    """Return the set of compact biogeographic realm codes for ``scientific``."""
    if not scientific:
        return frozenset()
    return species_ranges().get(scientific.strip().casefold(), frozenset())


@lru_cache(maxsize=1)
def bird_taxonomy() -> list[dict[str, Any]]:
    """Return the complete cleaned Aves species list (~11,150 species).

    Recovers valid bird species missing ``class == 'Aves'`` in OpenFauna while
    excluding all non-bird taxa and AudioSet sound classes.
    """
    all_items = taxonomy()
    aves_genera = {
        x['scientific'].split()[0]
        for x in all_items
        if x.get('class') == 'Aves' and ' ' in x.get('scientific', '')
    }
    birds: list[dict[str, Any]] = []
    seen_sci: set[str] = set()

    for raw in all_items:
        sci = str(raw.get('scientific', '')).strip()
        en = str(raw.get('en', '')).strip()
        zh = clean_zh(str(raw.get('zh', '')), en, sci)
        cls = str(raw.get('class', '')).strip()

        is_bird = False
        if cls == 'Aves' or sci in _FORCE_AVES_SCIENTIFIC:
            is_bird = True
        elif cls == '' and _BINOMIAL_RE.match(sci) and not sci.startswith('Human '):
            genus = sci.split()[0]
            words = set(re.findall(r'[a-z]+', en.lower()))
            has_non_bird = bool(words & _NON_BIRD_EN_WORDS) or any(c in _NON_BIRD_ZH_CHARS for c in zh)
            if not has_non_bird:
                if (
                    genus in aves_genera
                    or bool(words & _BIRD_EN_WORDS)
                    or any(c in _BIRD_ZH_CHARS for c in zh)
                    or any(sub in zh for sub in _BIRD_ZH_SUBSTRS)
                ):
                    is_bird = True

        if not is_bird:
            continue
        sci_key = sci.casefold()
        if sci_key in seen_sci:
            continue
        seen_sci.add(sci_key)
        birds.append({
            'scientific': sci,
            'en': en,
            'zh': zh,
            'class': 'Aves',
            'genus': sci.split()[0] if ' ' in sci else sci,
        })
    return birds


@lru_cache(maxsize=1)
def index() -> dict[str, dict[str, Any]]:
    """Lookup index prioritizing verified birds over non-bird entries."""
    result: dict[str, dict[str, Any]] = {}
    # First insert non-birds as fallback, then overwrite with cleaned bird taxonomy.
    for item in taxonomy():
        for label in (item.get('en', ''), item.get('scientific', '')):
            if label:
                result[normalize(label)] = item
    for bird in bird_taxonomy():
        for label in (bird['en'], bird['scientific']):
            if label:
                result[normalize(label)] = bird
    return result


def bilingual(label: str) -> dict[str, str]:
    """Map an English or scientific bird label to clean bilingual Chinese + English metadata."""
    raw = str(label or '').strip()
    if not raw:
        return {'name': '未知 / Unknown', 'name_en': 'Unknown', 'name_zh': '', 'scientific': ''}

    # Support pipe-delimited "中文名|英文名|拉丁名" (e.g. Dongniao API output)
    if '|' in raw:
        parts = [p.strip() for p in raw.split('|')]
        zh_part = clean_zh(parts[0]) if len(parts) > 0 else ''
        en_part = parts[1] if len(parts) > 1 else ''
        sci_part = parts[2] if len(parts) > 2 else ''
        looked = index().get(normalize(sci_part or en_part))
        if looked:
            en_part = en_part or looked.get('en', '')
            zh_part = zh_part or clean_zh(looked.get('zh', ''), en_part, sci_part)
            sci_part = sci_part or looked.get('scientific', '')
        en_disp = en_part or sci_part or raw
        return {
            'name': f'{zh_part or "中文名待补充"} / {en_disp}',
            'name_en': en_disp,
            'name_zh': zh_part,
            'scientific': sci_part,
        }

    corrected = _CORRECTIONS.get(raw.upper(), raw)
    key = normalize(corrected)
    target_key = normalize(_ALIASES.get(key, corrected))
    item = index().get(target_key)
    if item:
        en = item['en']
        scientific = item['scientific']
        zh = clean_zh(item.get('zh', ''), en, scientific)
    else:
        en = corrected.title() if corrected.isupper() else corrected
        zh = ''
        scientific = ''
    return {
        'name': f'{zh or "中文名待补充"} / {en}',
        'name_en': en,
        'name_zh': zh,
        'scientific': scientific,
    }


def is_species_in_realm(scientific: str, realm: str) -> bool:
    """Return True iff the exact species occurs in ``realm`` (IOC v15.2 species-level range)."""
    codes = _REALM_NAME_TO_CODE.get((realm or '').strip().lower(), ())
    if not codes or not scientific:
        return False
    sp_realms = species_realms(scientific)
    return any(code in sp_realms for code in codes)


def search_bird_taxonomy(
    query: str,
    *,
    realm: str = '',
    limit: int = 80,
) -> list[dict[str, Any]]:
    """Search the complete ~11,150-species bilingual bird taxonomy by Chinese, English, or scientific name.

    Local species occurring in ``realm`` are prioritized when ranking matches.
    """
    q = str(query or '').strip()
    q_cf = q.casefold()
    q_norm = normalize(q)
    tokens = [t for t in q_cf.split() if t]
    scored: list[tuple[int, int, str, dict[str, Any]]] = []

    for item in bird_taxonomy():
        zh = item.get('zh', '')
        en = item.get('en', '')
        sci = item.get('scientific', '')
        is_local = is_species_in_realm(sci, realm) if realm else False

        if not q_cf:
            if realm and not is_local:
                continue
            rank = 2
        else:
            zh_cf = zh.casefold()
            en_cf = en.casefold()
            sci_cf = sci.casefold()
            if q_cf == zh_cf or q_cf == en_cf or q_cf == sci_cf:
                rank = 0
            elif zh_cf.startswith(q_cf) or en_cf.startswith(q_cf) or sci_cf.startswith(q_cf):
                rank = 1
            elif q_cf in zh_cf or q_cf in en_cf or q_cf in sci_cf:
                rank = 2
            elif q_norm and (q_norm in normalize(en) or q_norm in normalize(sci)):
                rank = 3
            elif len(tokens) > 1 and all(t in f'{zh_cf} {en_cf} {sci_cf}' for t in tokens):
                rank = 3
            else:
                continue

        scored.append((
            rank,
            0 if is_local else 1,
            zh or en or sci,
            {
                'name': f'{zh or "中文名待补充"} / {en or sci}',
                'name_zh': zh,
                'name_en': en or sci,
                'scientific': sci,
                'regional_boost': is_local,
                'regional_source': 'IOC' if is_local else '',
            },
        ))

    scored.sort(key=lambda row: (row[0], row[1], row[2]))
    return [row[3] for row in scored[: max(1, int(limit))]]
