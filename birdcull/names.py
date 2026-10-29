"""Offline bilingual names derived from OpenFauna; see data/ATTRIBUTION.md."""
import json
import re
from functools import lru_cache
from pathlib import Path


def normalize(text):
    return re.sub(r'[^a-z0-9]', '', text.casefold().replace('grey', 'gray'))


@lru_cache(maxsize=1)
def taxonomy():
    return [bird for path in sorted((Path(__file__).parent / 'data').glob('names-*.json')) for bird in json.loads(path.read_text('utf-8'))]


@lru_cache(maxsize=1)
def index():
    result = {}
    for bird in taxonomy():
        for label in (bird['en'], bird['scientific']):
            result[normalize(label)] = bird
    return result


def bilingual(label):
    # Common dataset spellings, not fuzzy taxonomic merges.
    aliases = {'greyparrot':'Psittacus erithacus', 'africangreyparrot':'Psittacus erithacus',
               'europeanrobin':'Erithacus rubecula', 'eurasianmagpie':'Pica pica'}
    corrections = {
        'GROVED BILLED ANI':'Groove-billed Ani', 'EASTERN WIP POOR WILL':'Eastern Whip-poor-will',
        'VERMILION FLYCATHER':'Vermilion Flycatcher', 'ASIAN OPENBILL STORK':'Asian Openbill',
        'SPOON BILED SANDPIPER':'Spoon-billed Sandpiper', 'DOUBLE BRESTED CORMARANT':'Double-crested Cormorant',
        'LILAC ROLLER':'Lilac-breasted Roller', 'ASIAN CRESTED IBIS':'Crested Ibis',
        'IWI':'Iiwi', 'EARED PITA':'Eared Pitta', 'WALL CREAPER':'Wallcreeper',
        'BROWN CREPPER':'Brown Creeper', 'BLUE COAU':'Blue Coua', 'CHUKAR PARTRIDGE':'Chukar',
        'PARAKETT AUKLET':'Parakeet Auklet', 'FIRE TAILLED MYZORNIS':'Fire-tailed Myzornis',
        'MANDRIN DUCK':'Mandarin Duck', 'BALI STARLING':'Bali Myna', 'BUSH TURKEY':'Australian Brushturkey',
        'ROUGH LEG BUZZARD':'Rough-legged Buzzard', 'STRIPPED MANAKIN':'Striped Manakin',
        'RED WISKERED BULBUL':'Red-whiskered Bulbul', 'TAIWAN MAGPIE':'Taiwan Blue Magpie',
        'WHITE TAILED TROPIC':'White-tailed Tropicbird', 'TRUMPTER SWAN':'Trumpeter Swan',
        'BRANDT CORMARANT':"Brandt's Cormorant", 'EASTERN TOWEE':'Eastern Towhee',
        'ASIAN DOLLARD BIRD':'Oriental Dollarbird', 'TASMANIAN HEN':'Tasmanian Nativehen',
        'BLACKBURNIAM WARBLER':'Blackburnian Warbler', 'RUDY KINGFISHER':'Ruddy Kingfisher',
        'BROWN NOODY':'Brown Noddy', 'GREATOR SAGE GROUSE':'Greater Sage-Grouse',
        'CURL CRESTED ARACURI':'Curl-crested Aracari', 'ALBERTS TOWHEE':"Abert's Towhee",
        'PARAKETT  AUKLET':'Parakeet Auklet', 'ROSE BREASTED COCKATOO':'Galah',
        'CHESTNET BELLIED EUPHONIA':'Chestnut-bellied Euphonia', 'IMPERIAL SHAQ':'Imperial Shag',
        'GOLD WING WARBLER':'Golden-winged Warbler', 'SAMATRAN THRUSH':'Sumatran Thrush',
        'VENEZUELIAN TROUPIAL':'Venezuelan Troupial', 'RUFUOS MOTMOT':'Rufous Motmot',
        'ORANGE BRESTED BUNTING':'Orange-breasted Bunting', 'MALLARD DUCK':'Mallard',
        'BLONDE CRESTED WOODPECKER':'Blond-crested Woodpecker', 'INDIAN BUSTARD':'Great Indian Bustard',
        'BLACK TAIL CRAKE':'Black-tailed Crake', 'CRESTED WOOD PARTRIDGE':'Crested Partridge'}
    label = corrections.get(label.upper(), label)
    key = normalize(label)
    item = index().get(normalize(aliases.get(key, label)))
    if item:
        en,zh,scientific = item['en'],item['zh'],item['scientific']
    else:
        en,zh,scientific = label.title(),'',''
    return {'name': f'{zh or "中文名待补充"} / {en}', 'name_en': en,
            'name_zh': zh, 'scientific': scientific}
