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
    'dog', 'cat', 'bear', 'whale', 'dolphin', 'seal', 'snake', 'lizard',
    'turtle', 'fish', 'shark', 'cricket', 'katydid', 'cicada', 'beetle',
    'spider', 'antelope', 'lemur', 'squirrel', 'rabbit', 'hare', 'pika',
    'alligator', 'crocodile', 'salamander', 'newt', 'gibbon', 'macaque',
    'moth', 'butterfly', 'wasp', 'bee', 'mosquito', 'grasshopper', 'locust',
}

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

# Soft biogeographic genus hints for optional location-aware re-ranking.
# Never hard-excludes vagrants or migratory species; applies only a gentle logit boost.
REALM_GENERA: dict[str, set[str]] = {
    'east_asia': {
        'Alcedo', 'Aix', 'Anas', 'Ardea', 'Ardeola', 'Butorides', 'Egretta', 'Nycticorax',
        'Passer', 'Pica', 'Cyanopica', 'Urocissa', 'Garrulus', 'Corvus', 'Parus', 'Sittiparus',
        'Aegithalos', 'Pycnonotus', 'Hypsipetes', 'Spizixos', 'Zosterops', 'Copsychus',
        'Phoenicurus', 'Tarsiger', 'Luscinia', 'Turdus', 'Zoothera', 'Motacilla', 'Anthus',
        'Phylloscopus', 'Acrocephalus', 'Prinia', 'Cisticola', 'Orthotomus', 'Horornis',
        'Garrulax', 'Pterorhinus', 'Trochalopteron', 'Leiothrix', 'Alcippe', 'Yuhina', 'Paradoxornis',
        'Sinosuthora', 'Lanius', 'Dicrurus', 'Oriolus', 'Spodiopsar', 'Acridotheres', 'Gracupica',
        'Sturnus', 'Hirundo', 'Cecropis', 'Delichon', 'Spilopelia', 'Streptopelia', 'Columba',
        'Treron', 'Cuculus', 'Eudynamys', 'Centropus', 'Upupa', 'Halcyon', 'Ceryle', 'Megaceryle',
        'Merops', 'Eurystomus', 'Psilopogon', 'Dendrocopos', 'Picus', 'Yungipicus', 'Falco',
        'Accipiter', 'Milvus', 'Buteo', 'Haliaeetus', 'Pandion', 'Circus', 'Aegypius',
        'Grus', 'Fulica', 'Gallinula', 'Amaurornis', 'Hydrophasianus', 'Charadrius', 'Vanellus',
        'Calidris', 'Tringa', 'Actitis', 'Himantopus', 'Recurvirostra', 'Larus', 'Chroicocephalus',
        'Sterna', 'Chlidonias', 'Phalacrocorax', 'Podiceps', 'Tachybaptus', 'Cygnus', 'Anser',
        'Tadorna', 'Aythya', 'Mergus', 'Emberiza', 'Fringilla', 'Chloris', 'Carpodacus', 'Eophona',
        'Lonchura', 'Aethopyga', 'Dicaeum', 'Pericrocotus', 'Rhipidura', 'Terpsiphone',
        'Ficedula', 'Niltava', 'Cyornis', 'Muscicapa', 'Saxicola', 'Monticola', 'Enicurus',
        'Myophonus', 'Bubo', 'Otus', 'Glaucidium', 'Strix', 'Asio', 'Phasianus', 'Chrysolophus',
        'Lophura', 'Tragopan', 'Alectoris', 'Bambusicola', 'Nipponia', 'Platalea', 'Ciconia',
    },
    'southeast_asia': {
        'Alcedo', 'Halcyon', 'Pelargopsis', 'Ceyx', 'Merops', 'Anthracoceros', 'Buceros',
        'Pycnonotus', 'Alophoixus', 'Iole', 'Aethopyga', 'Cinnyris', 'Arachnothera', 'Dicaeum',
        'Zosterops', 'Orthotomus', 'Prinia', 'Copsychus', 'Rhipidura', 'Hypothymis', 'Terpsiphone',
        'Dicrurus', 'Oriolus', 'Acridotheres', 'Gracula', 'Aplonis', 'Pitta', 'Psilopogon',
        'Treron', 'Ducula', 'Chalcophaps', 'Spilopelia', 'Geopelia', 'Ardea', 'Egretta', 'Ardeola',
        'Ixobrychus', 'Amaurornis', 'Porphyrio', 'Haliastur', 'Spilornis', 'Nisaetus', 'Loriculus',
        'Psittacula', 'Lonchura', 'Passer', 'Chloropsis', 'Aegithina', 'Pericrocotus', 'Picus',
    },
    'north_america': {
        'Cardinalis', 'Cyanocitta', 'Aphelocoma', 'Poecile', 'Baeolophus', 'Sitta', 'Thryothorus',
        'Troglodytes', 'Sialia', 'Turdus', 'Catharus', 'Mimus', 'Dumetella', 'Toxostoma',
        'Bombycilla', 'Setophaga', 'Geothlypis', 'Vireo', 'Tyrannus', 'Sayornis', 'Empidonax',
        'Myiarchus', 'Melospiza', 'Zonotrichia', 'Junco', 'Spizella', 'Pipilo', 'Passerculus',
        'Agelaius', 'Quiscalus', 'Molothrus', 'Icterus', 'Sturnella', 'Haemorhous', 'Spinus',
        'Piranga', 'Pheucticus', 'Passerina', 'Archilochus', 'Calypte', 'Selasphorus',
        'Melanerpes', 'Dryobates', 'Colaptes', 'Dryocopus', 'Buteo', 'Accipiter', 'Haliaeetus',
        'Falco', 'Cathartes', 'Bubo', 'Strix', 'Megascops', 'Anas', 'Branta', 'Aix', 'Ardea',
        'Egretta', 'Zenaida', 'Corvus', 'Pica', 'Passer', 'Meleagris', 'Callipepla',
    },
    'europe': {
        'Erithacus', 'Turdus', 'Parus', 'Cyanistes', 'Periparus', 'Aegithalos', 'Sylvia',
        'Curruca', 'Phylloscopus', 'Acrocephalus', 'Regulus', 'Troglodytes', 'Prunella',
        'Motacilla', 'Anthus', 'Fringilla', 'Carduelis', 'Chloris', 'Linaria', 'Pyrrhula',
        'Coccothraustes', 'Emberiza', 'Passer', 'Sturnus', 'Pica', 'Garrulus', 'Corvus',
        'Coloeus', 'Alcedo', 'Picus', 'Dendrocopos', 'Columba', 'Streptopelia', 'Falco',
        'Accipiter', 'Buteo', 'Milvus', 'Circus', 'Aquila', 'Haliaeetus', 'Strix', 'Tyto',
        'Athene', 'Asio', 'Anas', 'Anser', 'Cygnus', 'Aythya', 'Podiceps', 'Ardea', 'Egretta',
        'Ciconia', 'Larus', 'Chroicocephalus', 'Sterna', 'Vanellus', 'Charadrius', 'Tringa',
        'Hirundo', 'Delichon', 'Apus', 'Phoenicurus', 'Saxicola', 'Oenanthe', 'Muscicapa',
        'Ficedula', 'Sitta', 'Certhia', 'Lanius', 'Oriolus', 'Upupa', 'Merops', 'Cuculus',
    },
    'oceania': {
        'Cacatua', 'Eolophus', 'Trichoglossus', 'Platycercus', 'Alisterus', 'Melopsittacus',
        'Nymphicus', 'Dacelo', 'Todiramphus', 'Malurus', 'Acanthiza', 'Sericornis', 'Gerygone',
        'Pardalotus', 'Acanthorhynchus', 'Phylidonyris', 'Manorina', 'Anthochaera', 'Lichenostomus',
        'Gymnorhina', 'Cracticus', 'Strepera', 'Rhipidura', 'Grallina', 'Corcorax', 'Pachycephala',
        'Colluricincla', 'Petroica', 'Eopsaltria', 'Zosterops', 'Hirundo', 'Corvus', 'Ptilonorhynchus',
        'Menura', 'Dromaius', 'Apteryx', 'Nestor', 'Prosthemadera', 'Anthornis', 'Ocyphaps',
    },
    'africa': {
        'Ploceus', 'Euplectes', 'Quelea', 'Vidua', 'Estrilda', 'Lagonosticta', 'Uraeginthus',
        'Nectarinia', 'Cinnyris', 'Chalcomitra', 'Lamprotornis', 'Creatophora', 'Buphagus',
        'Laniarius', 'Malaconotus', 'Tchagra', 'Dryoscopus', 'Batis', 'Pycnonotus', 'Andropadus',
        'Cisticola', 'Prinia', 'Apalis', 'Camaroptera', 'Cossypha', 'Turdus', 'Merops', 'Coracias',
        'Halcyon', 'Ceryle', 'Tockus', 'Bucorvus', 'Tauraco', 'Crinifer', 'Agapornis', 'Poicephalus',
        'Psittacus', 'Struthio', 'Sagittarius', 'Terathopius', 'Polemaetus', 'Gyps', 'Torgos',
        'Balearica', 'Scopus', 'Balaeniceps', 'Ardea', 'Egretta', 'Alopochen', 'Numida', 'Francolinus',
    },
    'south_america': {
        'Amazona', 'Ara', 'Aratinga', 'Pyrrhura', 'Brotogeris', 'Forpus', 'Ramphastos',
        'Pteroglossus', 'Aulacorhynchus', 'Amazilia', 'Anthracothorax', 'Chlorostilbon',
        'Colibri', 'Heliodoxa', 'Phaethornis', 'Thalurania', 'Tangara', 'Thraupis', 'Ramphocelus',
        'Dacnis', 'Cyanerpes', 'Euphonia', 'Sporophila', 'Saltator', 'Sicalis', 'Zonotrichia',
        'Tyrannus', 'Pitangus', 'Myiozetetes', 'Elaenia', 'Todirostrum', 'Pyrocephalus',
        'Furnarius', 'Synallaxis', 'Dendrocolaptes', 'Thamnophilus', 'Myrmotherula', 'Pipra',
        'Cotinga', 'Rupicola', 'Trogon', 'Pharomachrus', 'Momotus', 'Galbula', 'Bucco',
        'Cacicus', 'Psarocolius', 'Icterus', 'Turdus', 'Mimus', 'Troglodytes', 'Harpia',
        'Caracara', 'Vultur', 'Sarcoramphus', 'Jabiru', 'Anhima', 'Tinamus', 'Penelope', 'Crax',
    },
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
def bird_taxonomy() -> list[dict[str, Any]]:
    """Return the complete cleaned Aves species list (~11,170 species).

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
            has_non_bird = bool(words & _NON_BIRD_EN_WORDS)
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
    """Return True if the species' genus is common in the given biogeographic realm."""
    if not realm or realm not in REALM_GENERA:
        return False
    genus = scientific.split()[0] if scientific else ''
    return genus in REALM_GENERA[realm]
