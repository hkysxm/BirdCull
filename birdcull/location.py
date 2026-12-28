"""Shooting location customization: global province/state catalog, online place search, opt-in IP lookup, and EXIF GPS."""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

REGIONS: list[str] = [
    '未指定',
    '中国大陆',
    '中国香港',
    '中国澳门',
    '中国台湾',
    '东亚（日韩等）',
    '东南亚',
    '南亚',
    '欧洲',
    '非洲',
    '北美洲',
    '南美洲',
    '大洋洲',
    '南极洲',
    '其他',
]

# Region -> coarse biogeographic realm
REGION_TO_REALM: dict[str, str] = {
    '中国大陆': 'east_asia',
    '中国香港': 'east_asia',
    '中国澳门': 'east_asia',
    '中国台湾': 'east_asia',
    '东亚（日韩等）': 'east_asia',
    '东亚': 'east_asia',
    '东南亚': 'southeast_asia',
    '南亚': 'south_asia',
    '欧洲': 'europe',
    '非洲': 'africa',
    '北美洲': 'north_america',
    '南美洲': 'south_america',
    '大洋洲': 'oceania',
    '南极洲': 'antarctica',
}

REALM_DISPLAY_NAMES: dict[str, str] = {
    'east_asia': '中国大陆 / 港澳物种分布库',
    'taiwan': '中国台湾物种分布库',
    'japan': '日本物种分布库',
    'korea': '韩国 / 朝鲜半岛物种分布库',
    'east_asia_other': '东亚（中日韩）物种分布库',
    'southeast_asia': '东南亚物种分布库',
    'south_asia': '南亚物种分布库',
    'middle_east': '中东 / 西亚物种分布库',
    'central_asia': '中亚物种分布库',
    'europe': '欧洲物种分布库',
    'africa': '非洲物种分布库',
    'north_america': '北美洲物种分布库',
    'south_america': '南美洲物种分布库',
    'oceania': '大洋洲物种分布库',
    'antarctica': '南极洲物种分布库',
    '': '全球鸟种库（不做地区加权）',
}

# Mapping to official eBird API 2.0 country/region codes
REGION_TO_EBIRD_CODE: dict[str, str] = {
    '中国大陆': 'CN',
    '中国香港': 'HK',
    '中国澳门': 'MO',
    '中国台湾': 'TW',
    '北美洲': 'US',
    '大洋洲': 'AU',
}

# Mapping to Dongniao BirdID v2 `area` country/region codes
REGION_TO_DONGNIAO_AREA: dict[str, str] = {
    '中国大陆': 'CN',
    '中国香港': 'HK',
    '中国澳门': 'MO',
    '中国台湾': 'TW',
    '东亚（日韩等）': 'WORLD',
    '东南亚': 'WORLD',
    '南亚': 'WORLD',
    '欧洲': 'WORLD',
    '非洲': 'WORLD',
    '北美洲': 'US',
    '南美洲': 'WORLD',
    '大洋洲': 'AU',
}

_COUNTRY_CODE_TO_REGION: dict[str, str] = {
    # China & East Asia
    'CN': '中国大陆',
    'HK': '中国香港',
    'MO': '中国澳门',
    'TW': '中国台湾',
    'JP': '东亚（日韩等）',
    'KR': '东亚（日韩等）',
    'KP': '东亚（日韩等）',
    'MN': '东亚（日韩等）',
    # Southeast Asia
    'SG': '东南亚',
    'MY': '东南亚',
    'TH': '东南亚',
    'VN': '东南亚',
    'ID': '东南亚',
    'PH': '东南亚',
    'MM': '东南亚',
    'KH': '东南亚',
    'LA': '东南亚',
    'BN': '东南亚',
    'TL': '东南亚',
    # South Asia
    'IN': '南亚',
    'NP': '南亚',
    'LK': '南亚',
    'PK': '南亚',
    'BD': '南亚',
    'BT': '南亚',
    'MV': '南亚',
    # North & Central America / Caribbean
    'US': '北美洲',
    'CA': '北美洲',
    'MX': '北美洲',
    'CR': '北美洲',
    'PA': '北美洲',
    'GT': '北美洲',
    'BZ': '北美洲',
    'HN': '北美洲',
    'NI': '北美洲',
    'SV': '北美洲',
    'CU': '北美洲',
    'JM': '北美洲',
    'DO': '北美洲',
    'PR': '北美洲',
    'BS': '北美洲',
    # South America
    'BR': '南美洲',
    'AR': '南美洲',
    'CL': '南美洲',
    'CO': '南美洲',
    'PE': '南美洲',
    'EC': '南美洲',
    'BO': '南美洲',
    'VE': '南美洲',
    'UY': '南美洲',
    'PY': '南美洲',
    'GY': '南美洲',
    'SR': '南美洲',
    # Oceania
    'AU': '大洋洲',
    'NZ': '大洋洲',
    'PG': '大洋洲',
    'FJ': '大洋洲',
    'NC': '大洋洲',
    # Europe
    'GB': '欧洲',
    'IE': '欧洲',
    'DE': '欧洲',
    'FR': '欧洲',
    'IT': '欧洲',
    'ES': '欧洲',
    'PT': '欧洲',
    'NL': '欧洲',
    'BE': '欧洲',
    'LU': '欧洲',
    'SE': '欧洲',
    'NO': '欧洲',
    'FI': '欧洲',
    'DK': '欧洲',
    'IS': '欧洲',
    'CH': '欧洲',
    'AT': '欧洲',
    'PL': '欧洲',
    'CZ': '欧洲',
    'SK': '欧洲',
    'HU': '欧洲',
    'RO': '欧洲',
    'BG': '欧洲',
    'GR': '欧洲',
    'HR': '欧洲',
    'SI': '欧洲',
    'RS': '欧洲',
    'UA': '欧洲',
    'EE': '欧洲',
    'LV': '欧洲',
    'LT': '欧洲',
    'RU': '欧洲',
    'TR': '欧洲',
    'CY': '欧洲',
    # Africa
    'ZA': '非洲',
    'KE': '非洲',
    'TZ': '非洲',
    'UG': '非洲',
    'RW': '非洲',
    'ET': '非洲',
    'EG': '非洲',
    'MA': '非洲',
    'TN': '非洲',
    'DZ': '非洲',
    'NA': '非洲',
    'BW': '非洲',
    'ZW': '非洲',
    'ZM': '非洲',
    'MG': '非洲',
    'GH': '非洲',
    'NG': '非洲',
    'SN': '非洲',
    'CM': '非洲',
    # Antarctica
    'AQ': '南极洲',
}


def _entry(
    display: str,
    region: str,
    place: str,
    country_code: str,
    lat: float | None,
    lon: float | None,
    aliases: str = '',
) -> dict[str, Any]:
    return {
        'display': display,
        'region': region,
        'place': place,
        'country_code': country_code,
        'lat': lat,
        'lon': lon,
        'aliases': aliases,
    }


# Standardized offline catalog: global countries + complete Chinese 34 provincial divisions
# and major global provinces/states. Common city/wetland aliases are kept for convenient
# offline lookup while online search (`search_locations_online`) handles any county/district/park.
LOCATION_CATALOG: list[dict[str, Any]] = [
    # ---- Broad regions ----
    _entry('未指定（全球鸟种库，不按地区加权）', '未指定', '', '', None, None, 'global worldwide all 全球 不限 未指定'),
    _entry('中国大陆（全国）', '中国大陆', '', 'CN', None, None, 'china mainland cn zhongguo 中国 大陆'),
    # ---- China: Complete 34 Provincial-Level Divisions (省级) ----
    _entry('中国大陆 · 北京市', '中国大陆', '北京市', 'CN', 39.9042, 116.4074, 'beijing bj yeyahu miyun 北京 北京市 野鸭湖 延庆 密云 奥森 圆明园'),
    _entry('中国大陆 · 天津市', '中国大陆', '天津市', 'CN', 39.0842, 117.2009, 'tianjin tj beidagang qilihai 天津 天津市 北大港 七里海'),
    _entry('中国大陆 · 上海市', '中国大陆', '上海市', 'CN', 31.2304, 121.4737, 'shanghai sh chongming dongtan nanhui 上海 上海市 崇明 东滩 南汇'),
    _entry('中国大陆 · 重庆市', '中国大陆', '重庆市', 'CN', 29.5630, 106.5516, 'chongqing cq 重庆 重庆市 梁平'),
    _entry('中国大陆 · 河北省', '中国大陆', '河北省', 'CN', 38.0428, 114.5149, 'hebei beidaihe qinhuangdao hengshui caofeidian shijiazhuang tangshan 河北 河北省 北戴河 秦皇岛 衡水湖 曹妃甸 唐山 石家庄'),
    _entry('中国大陆 · 山西省', '中国大陆', '山西省', 'CN', 37.8706, 112.5489, 'shanxi taiyuan yuncheng 山西 山西省 太原 运城 盐湖'),
    _entry('中国大陆 · 内蒙古自治区', '中国大陆', '内蒙古自治区', 'CN', 40.8414, 111.7519, 'neimenggu inner mongolia hohhot hulunbuir dali 内蒙古 呼和浩特 呼伦贝尔 达里湖 乌梁素海'),
    _entry('中国大陆 · 辽宁省', '中国大陆', '辽宁省', 'CN', 41.8057, 123.4315, 'liaoning shenyang dalian dandong yalu panjin 辽宁 辽宁省 沈阳 大连 丹东 鸭绿江口 盘锦 辽河口'),
    _entry('中国大陆 · 吉林省', '中国大陆', '吉林省', 'CN', 43.8171, 125.3235, 'jilin changchun xianghai momoge 吉林 吉林省 长春 向海 莫莫格 查干湖 长白山'),
    _entry('中国大陆 · 黑龙江省', '中国大陆', '黑龙江省', 'CN', 45.8038, 126.5350, 'heilongjiang harbin qiqihar zhalong xingkai 黑龙江 黑龙江省 哈尔滨 齐齐哈尔 扎龙 兴凯湖'),
    _entry('中国大陆 · 江苏省', '中国大陆', '江苏省', 'CN', 32.0603, 118.7969, 'jiangsu nanjing suzhou wuxi yancheng tiaozini dongtai dafeng lianyungang nantong 江苏 江苏省 南京 苏州 无锡 盐城 条子泥 东台 大丰 连云港 南通 太湖'),
    _entry('中国大陆 · 浙江省', '中国大陆', '浙江省', 'CN', 30.2741, 120.1551, 'zhejiang hangzhou xixi ningbo zhoushan wenzhou hangzhouwan 浙江 浙江省 杭州 西溪 宁波 舟山 温州 杭州湾 钱塘江'),
    _entry('中国大陆 · 安徽省', '中国大陆', '安徽省', 'CN', 31.8206, 117.2272, 'anhui hefei shengjin huangshan 安徽 安徽省 合肥 升金湖 黄山 巢湖'),
    _entry('中国大陆 · 福建省', '中国大陆', '福建省', 'CN', 26.0745, 119.2965, 'fujian fuzhou minjiang xiamen mingxi wuyishan 福建 福建省 福州 闽江 厦门 明溪 武夷山 泉州'),
    _entry('中国大陆 · 江西省', '中国大陆', '江西省', 'CN', 28.6829, 115.8582, 'jiangxi nanchang poyang wuyuan 江西 江西省 南昌 鄱阳湖 婺源 九江'),
    _entry('中国大陆 · 山东省', '中国大陆', '山东省', 'CN', 36.6512, 117.1201, 'shandong jinan qingdao dongying rongcheng weihai yantai 山东 山东省 济南 青岛 东营 黄河口 荣成 威海 烟台 天鹅湖'),
    _entry('中国大陆 · 河南省', '中国大陆', '河南省', 'CN', 34.7466, 113.6253, 'henan zhengzhou dongzhai sanmenxia luoyang 河南 河南省 郑州 董寨 三门峡 洛阳'),
    _entry('中国大陆 · 湖北省', '中国大陆', '湖北省', 'CN', 30.5928, 114.3055, 'hubei wuhan chenhu shennongjia 湖北 湖北省 武汉 沉湖 府河 神农架'),
    _entry('中国大陆 · 湖南省', '中国大陆', '湖南省', 'CN', 28.2282, 112.9388, 'hunan changsha dongting yueyang zhangjiajie 湖南 湖南省 长沙 洞庭湖 岳阳 张家界'),
    _entry('中国大陆 · 广东省', '中国大陆', '广东省', 'CN', 23.1291, 113.2644, 'guangdong guangzhou shenzhen zhuhai zhanjiang nansha futian 广东 广东省 广州 深圳 深圳湾 福田 红树林 南沙 珠海 湛江 雷州 海珠'),
    _entry('中国大陆 · 广西壮族自治区', '中国大陆', '广西壮族自治区', 'CN', 22.8170, 108.3665, 'guangxi nanning nonggang beihai guilin 广西 南宁 弄岗 北海 涠洲岛 桂林'),
    _entry('中国大陆 · 海南省', '中国大陆', '海南省', 'CN', 20.0440, 110.1999, 'hainan haikou sanya bawangling jianfengling 海南 海南省 海口 三亚 霸王岭 尖峰岭 东寨港'),
    _entry('中国大陆 · 四川省', '中国大陆', '四川省', 'CN', 30.5728, 104.0668, 'sichuan chengdu yaan ruoergai zoige tangjiahe wolong ganzi aba 四川 四川省 成都 雅安 龙泉山 青龙湖 若尔盖 唐家河 卧龙 甘孜 阿坝 峨眉山'),
    _entry('中国大陆 · 贵州省', '中国大陆', '贵州省', 'CN', 26.6470, 106.6302, 'guizhou guiyang caohai weining 贵州 贵州省 贵阳 草海 威宁 梵净山'),
    _entry('中国大陆 · 云南省', '中国大陆', '云南省', 'CN', 25.0389, 102.7183, 'yunnan kunming dianchi baoshan gaoligong baihualing yingjiang xishuangbanna dali lijiang shangrila 云南 云南省 昆明 滇池 保山 高黎贡山 百花岭 腾冲 盈江 西双版纳 大理 洱海 丽江 香格里拉'),
    _entry('中国大陆 · 西藏自治区', '中国大陆', '西藏自治区', 'CN', 29.6500, 91.1300, 'tibet xizang lhasa nyingchi linzhi medog 西藏 拉萨 林芝 墨脱 纳木错 雅鲁藏布江'),
    _entry('中国大陆 · 陕西省', '中国大陆', '陕西省', 'CN', 34.3416, 108.9398, 'shaanxi xian yangxian qinling hanzhong 陕西 陕西省 西安 洋县 朱鹮 秦岭 汉中'),
    _entry('中国大陆 · 甘肃省', '中国大陆', '甘肃省', 'CN', 36.0611, 103.8343, 'gansu lanzhou zhangye gannan dunhuang 甘肃 甘肃省 兰州 张掖 甘南 敦煌'),
    _entry('中国大陆 · 青海省', '中国大陆', '青海省', 'CN', 36.6171, 101.7782, 'qinghai xining qinghai lake yushu 青海 青海省 西宁 青海湖 三江源 玉树 柴达木'),
    _entry('中国大陆 · 宁夏回族自治区', '中国大陆', '宁夏回族自治区', 'CN', 38.4872, 106.2309, 'ningxia yinchuan shahu 宁夏 银川 沙湖 贺兰山'),
    _entry('中国大陆 · 新疆维吾尔自治区', '中国大陆', '新疆维吾尔自治区', 'CN', 43.8256, 87.6168, 'xinjiang urumqi altay kashgar ili bayanbulak 新疆 乌鲁木齐 阿勒泰 喀什 伊犁 巴音布鲁克 赛里木湖'),
    _entry('中国香港', '中国香港', '香港', 'HK', 22.3193, 114.1694, 'hong kong hk xianggang mai po maipo mipu 香港 米埔 新界'),
    _entry('中国澳门', '中国澳门', '澳门', 'MO', 22.1987, 113.5439, 'macau macao mo aomen 澳门 路氹'),
    _entry('中国台湾', '中国台湾', '台湾', 'TW', 23.6978, 120.9605, 'taiwan tw taipei tainan kaohsiung taichung guandu qigu 台湾 台北 台南 高雄 台中 花莲 阿里山 大雪山 关渡 七股'),
    # ---- East Asia (outside China) ----
    _entry('东亚 · 日本（全国）', '东亚（日韩等）', '日本', 'JP', 35.6762, 139.6503, 'japan jp 日本'),
    _entry('东亚 · 日本 · 北海道', '东亚（日韩等）', '日本 北海道', 'JP', 43.0618, 141.3545, 'japan hokkaido sapporo kushiro jp 日本 北海道 札幌 钏路'),
    _entry('东亚 · 日本 · 关东 / 东京都', '东亚（日韩等）', '日本 东京都', 'JP', 35.6762, 139.6503, 'japan tokyo kanto yokohama chiba jp 日本 东京 东京都 关东 横滨 千叶'),
    _entry('东亚 · 日本 · 关西（大阪 / 京都）', '东亚（日韩等）', '日本 关西', 'JP', 34.6937, 135.5023, 'japan osaka kyoto kansai nara jp 日本 大阪 京都 关西 奈良'),
    _entry('东亚 · 日本 · 九州 / 冲绳', '东亚（日韩等）', '日本 九州', 'JP', 33.5902, 130.4017, 'japan kyushu fukuoka okinawa kagoshima izumi jp 日本 九州 福冈 冲绳 鹿儿岛 出水'),
    _entry('东亚 · 韩国', '东亚（日韩等）', '韩国', 'KR', 37.5665, 126.9780, 'korea south korea kr seoul jeju busan suncheon 韩国 首尔 济州 釜山 顺天湾'),
    _entry('东亚 · 蒙古', '东亚（日韩等）', '蒙古', 'MN', 47.9184, 106.9177, 'mongolia mn ulaanbaatar 蒙古 乌兰巴托'),
    _entry('东亚（日韩等）', '东亚（日韩等）', '', '', None, None, 'east asia 东亚'),
    # ---- Southeast Asia ----
    _entry('东南亚 · 泰国', '东南亚', '泰国', 'TH', 13.7563, 100.5018, 'thailand th bangkok chiang mai doi inthanon phuket 泰国 曼谷 清迈 因他暖 普吉'),
    _entry('东南亚 · 新加坡', '东南亚', '新加坡', 'SG', 1.3521, 103.8198, 'singapore sg sungei buloh 新加坡 双溪布洛'),
    _entry('东南亚 · 马来西亚', '东南亚', '马来西亚', 'MY', 3.1390, 101.6869, 'malaysia my sabah sarawak borneo kuala lumpur penang 马来西亚 沙巴 砂拉越 婆罗洲 吉隆坡 槟城'),
    _entry('东南亚 · 越南', '东南亚', '越南', 'VN', 21.0285, 105.8542, 'vietnam vn hanoi ho chi minh da nang 越南 河内 胡志明 岘港'),
    _entry('东南亚 · 印度尼西亚', '东南亚', '印度尼西亚', 'ID', -6.2088, 106.8456, 'indonesia id bali java sumatra sulawesi papua jakarta 印尼 印度尼西亚 巴厘岛 爪哇 苏门答腊 苏拉威西'),
    _entry('东南亚 · 菲律宾', '东南亚', '菲律宾', 'PH', 14.5995, 120.9842, 'philippines ph manila luzon palawan mindanao 菲律宾 马尼拉 吕宋 巴拉望'),
    _entry('东南亚 · 缅甸', '东南亚', '缅甸', 'MM', 19.7633, 96.0785, 'myanmar burma mm yangon mandalay 缅甸 仰光 曼德勒'),
    _entry('东南亚 · 柬埔寨 / 老挝', '东南亚', '柬埔寨', 'KH', 11.5564, 104.9282, 'cambodia laos kh la phnom penh vientiane 柬埔寨 老挝 金边 万象'),
    _entry('东南亚', '东南亚', '', '', None, None, 'southeast asia 东南亚'),
    # ---- South Asia ----
    _entry('南亚 · 印度', '南亚', '印度', 'IN', 28.6139, 77.2090, 'india in delhi mumbai assam kerala himachal 印度 新德里 孟买 阿萨姆'),
    _entry('南亚 · 尼泊尔', '南亚', '尼泊尔', 'NP', 27.7172, 85.3240, 'nepal np kathmandu pokhara chitwan 尼泊尔 加德满都 奇特旺'),
    _entry('南亚 · 斯里兰卡', '南亚', '斯里兰卡', 'LK', 6.9271, 79.8612, 'sri lanka lk colombo sinharaja 斯里兰卡 科伦坡'),
    _entry('南亚 · 不丹 / 巴基斯坦 / 孟加拉国', '南亚', '南亚', 'BT', 27.4728, 89.6390, 'bhutan pakistan bangladesh bt pk bd 不丹 巴基斯坦 孟加拉 南亚'),
    _entry('南亚', '南亚', '', '', None, None, 'south asia 南亚'),
    # ---- Europe ----
    _entry('欧洲 · 英国', '欧洲', '英国', 'GB', 51.5072, -0.1276, 'uk united kingdom britain england scotland wales london gb 英国 英格兰 苏格兰 威尔士 伦敦'),
    _entry('欧洲 · 法国', '欧洲', '法国', 'FR', 48.8566, 2.3522, 'france fr paris camargue provence 法国 巴黎 卡马格 普罗旺斯'),
    _entry('欧洲 · 德国', '欧洲', '德国', 'DE', 52.5200, 13.4050, 'germany de berlin munich bavaria hamburg 德国 柏林 慕尼黑 巴伐利亚 汉堡'),
    _entry('欧洲 · 西班牙', '欧洲', '西班牙', 'ES', 40.4168, -3.7038, 'spain es madrid barcelona andalusia extremadura 西班牙 马德里 巴塞罗那 安达卢西亚'),
    _entry('欧洲 · 葡萄牙', '欧洲', '葡萄牙', 'PT', 38.7223, -9.1393, 'portugal pt lisbon algarve 葡萄牙 里斯本'),
    _entry('欧洲 · 意大利', '欧洲', '意大利', 'IT', 41.9028, 12.4964, 'italy it rome milan venice tuscany 意大利 罗马 米兰 威尼斯 托斯卡纳'),
    _entry('欧洲 · 荷兰 / 比利时', '欧洲', '荷兰', 'NL', 52.3676, 4.9041, 'netherlands belgium nl be amsterdam brussels 荷兰 比利时 阿姆斯特丹 布鲁塞尔'),
    _entry('欧洲 · 瑞士 / 奥地利', '欧洲', '瑞士', 'CH', 46.9480, 7.4474, 'switzerland austria ch at zurich geneva vienna 瑞士 奥地利 苏黎世 日内瓦 维也纳'),
    _entry('欧洲 · 波兰 / 捷克 / 匈牙利', '欧洲', '波兰', 'PL', 52.2297, 21.0122, 'poland czech hungary pl cz hu warsaw prague budapest 波兰 捷克 匈牙利 华沙 布拉格 布达佩斯'),
    _entry('欧洲 · 挪威', '欧洲', '挪威', 'NO', 59.9139, 10.7522, 'norway no oslo tromso lofoten varanger 挪威 奥斯陆 特罗姆瑟 罗弗敦'),
    _entry('欧洲 · 瑞典 / 芬兰 / 丹麦', '欧洲', '瑞典', 'SE', 59.3293, 18.0686, 'sweden finland denmark se fi dk stockholm helsinki copenhagen 瑞典 芬兰 丹麦 斯德哥尔摩 赫尔辛基 哥本哈根 北欧'),
    _entry('欧洲 · 冰岛', '欧洲', '冰岛', 'IS', 64.1466, -21.9426, 'iceland is reykjavik 冰岛 雷克雅未克'),
    _entry('欧洲 · 希腊 / 土耳其', '欧洲', '希腊', 'GR', 37.9838, 23.7275, 'greece turkey gr tr athens istanbul 希腊 土耳其 雅典 伊斯坦布尔'),
    _entry('欧洲 · 俄罗斯', '欧洲', '俄罗斯', 'RU', 55.7558, 37.6173, 'russia ru moscow saint petersburg siberia 俄罗斯 莫斯科 圣彼得堡 西伯利亚'),
    _entry('欧洲', '欧洲', '', '', None, None, 'europe eu 欧洲'),
    # ---- North America (Countries & Major States / Provinces) ----
    _entry('北美洲 · 美国（全国）', '北美洲', '美国', 'US', 39.8283, -98.5795, 'usa us united states america 美国'),
    _entry('北美洲 · 美国 · 加利福尼亚州', '北美洲', '美国 加利福尼亚州', 'US', 36.7783, -119.4179, 'california ca los angeles san francisco monterey san diego 加州 加利福尼亚 洛杉矶 旧金山 圣地亚哥'),
    _entry('北美洲 · 美国 · 佛罗里达州', '北美洲', '美国 佛罗里达州', 'US', 27.6648, -81.5158, 'florida fl miami everglades orlando 佛罗里达 迈阿密 大沼泽地'),
    _entry('北美洲 · 美国 · 德克萨斯州', '北美洲', '美国 德克萨斯州', 'US', 31.9686, -99.9018, 'texas tx houston austin dallas rio grande 德州 德克萨斯 休斯顿'),
    _entry('北美洲 · 美国 · 纽约州 / 东北部', '北美洲', '美国 纽约州', 'US', 40.7128, -74.0060, 'new york ny boston massachusetts new jersey maine 纽约 波士顿 麻省 缅因'),
    _entry('北美洲 · 美国 · 华盛顿州 / 俄勒冈州', '北美洲', '美国 华盛顿州', 'US', 47.7511, -120.7401, 'washington wa oregon or seattle portland 华盛顿州 俄勒冈 西雅图 波特兰'),
    _entry('北美洲 · 美国 · 亚利桑那州 / 科罗拉多州', '北美洲', '美国 亚利桑那州', 'US', 34.0489, -111.0937, 'arizona az colorado co utah new mexico tucson 亚利桑那 科罗拉多 犹他'),
    _entry('北美洲 · 美国 · 阿拉斯加州', '北美洲', '美国 阿拉斯加州', 'US', 64.2008, -149.4937, 'alaska ak anchorage nome 阿拉斯加 安克雷奇'),
    _entry('北美洲 · 美国 · 夏威夷州', '北美洲', '美国 夏威夷州', 'US', 19.8968, -155.5828, 'hawaii hi honolulu maui kauai 夏威夷 檀香山'),
    _entry('北美洲 · 加拿大（全国）', '北美洲', '加拿大', 'CA', 56.1304, -106.3468, 'canada ca 加拿大'),
    _entry('北美洲 · 加拿大 · 不列颠哥伦比亚省', '北美洲', '加拿大 不列颠哥伦比亚省', 'CA', 53.7267, -127.6476, 'british columbia bc vancouver victoria canada 不列颠哥伦比亚 卑诗 温哥华 维多利亚'),
    _entry('北美洲 · 加拿大 · 安大略省 / 魁北克省', '北美洲', '加拿大 安大略省', 'CA', 43.6532, -79.3832, 'ontario quebec toronto ottawa montreal point pelee canada 安大略 魁北克 多伦多 渥太华 蒙特利尔'),
    _entry('北美洲 · 加拿大 · 阿尔伯塔省', '北美洲', '加拿大 阿尔伯塔省', 'CA', 53.9333, -116.5765, 'alberta calgary edmonton banff canada 阿尔伯塔 卡尔加里 班夫'),
    _entry('北美洲 · 墨西哥', '北美洲', '墨西哥', 'MX', 23.6345, -102.5528, 'mexico mx yucatan oaxaca 墨西哥'),
    _entry('北美洲 · 哥斯达黎加 / 巴拿马', '北美洲', '哥斯达黎加', 'CR', 9.7489, -83.7534, 'costa rica panama cr pa monteverde 哥斯达黎加 巴拿马 中美洲'),
    _entry('北美洲', '北美洲', '', '', None, None, 'north america 北美 北美洲'),
    # ---- South America ----
    _entry('南美洲 · 巴西', '南美洲', '巴西', 'BR', -14.2350, -51.9253, 'brazil br pantanal amazon rio sao paulo 巴西 潘塔纳尔 亚马逊'),
    _entry('南美洲 · 哥伦比亚', '南美洲', '哥伦比亚', 'CO', 4.5709, -74.2973, 'colombia co bogota medellin 哥伦比亚'),
    _entry('南美洲 · 秘鲁', '南美洲', '秘鲁', 'PE', -9.1900, -75.0152, 'peru pe lima cusco manu 秘鲁 利马 库斯科'),
    _entry('南美洲 · 厄瓜多尔（含加拉帕戈斯）', '南美洲', '厄瓜多尔', 'EC', -1.8312, -78.1834, 'ecuador ec quito galapagos mindo 厄瓜多尔 加拉帕戈斯'),
    _entry('南美洲 · 阿根廷 / 智利', '南美洲', '阿根廷', 'AR', -38.4161, -63.6167, 'argentina chile ar cl patagonia santiago buenos aires 阿根廷 智利 巴塔哥尼亚'),
    _entry('南美洲', '南美洲', '', '', None, None, 'south america 南美 南美洲'),
    # ---- Oceania (Australia States & New Zealand) ----
    _entry('大洋洲 · 澳大利亚（全国）', '大洋洲', '澳大利亚', 'AU', -25.2744, 133.7751, 'australia au 澳大利亚 澳洲'),
    _entry('大洋洲 · 澳大利亚 · 新南威尔士州', '大洋洲', '澳大利亚 新南威尔士州', 'AU', -33.8688, 151.2093, 'new south wales nsw sydney canberra australia 新南威尔士 悉尼 堪培拉'),
    _entry('大洋洲 · 澳大利亚 · 维多利亚州', '大洋洲', '澳大利亚 维多利亚州', 'AU', -37.8136, 144.9631, 'victoria vic melbourne australia 维多利亚 墨尔本'),
    _entry('大洋洲 · 澳大利亚 · 昆士兰州', '大洋洲', '澳大利亚 昆士兰州', 'AU', -20.9176, 142.7028, 'queensland qld brisbane cairns daintree australia 昆士兰 布里斯班 凯恩斯'),
    _entry('大洋洲 · 澳大利亚 · 西澳大利亚州', '大洋洲', '澳大利亚 西澳大利亚州', 'AU', -31.9505, 115.8605, 'western australia wa perth broome australia 西澳 西澳大利亚 珀斯 布鲁姆'),
    _entry('大洋洲 · 澳大利亚 · 南澳大利亚州 / 塔斯马尼亚州', '大洋洲', '澳大利亚 塔斯马尼亚州', 'AU', -42.8821, 147.3272, 'south australia tasmania sa tas adelaide hobart australia 南澳 塔斯马尼亚 阿德莱德 霍巴特'),
    _entry('大洋洲 · 澳大利亚 · 北领地', '大洋洲', '澳大利亚 北领地', 'AU', -12.4634, 130.8456, 'northern territory nt darwin kakadu australia 北领地 达尔文 卡卡杜'),
    _entry('大洋洲 · 新西兰', '大洋洲', '新西兰', 'NZ', -40.9006, 174.8860, 'new zealand nz auckland wellington christchurch queenstown 新西兰 奥克兰 惠灵顿 基督城 皇后镇 南岛 北岛'),
    _entry('大洋洲', '大洋洲', '', '', None, None, 'oceania 大洋洲'),
    # ---- Africa & Antarctica ----
    _entry('非洲 · 肯尼亚', '非洲', '肯尼亚', 'KE', -1.2921, 36.8219, 'kenya ke nairobi masai mara nakuru 肯尼亚 内罗毕 马赛马拉'),
    _entry('非洲 · 坦桑尼亚', '非洲', '坦桑尼亚', 'TZ', -6.3690, 34.8888, 'tanzania tz serengeti arusha ngorongoro 坦桑尼亚 塞伦盖蒂'),
    _entry('非洲 · 南非', '非洲', '南非', 'ZA', -30.5595, 22.9375, 'south africa za cape town kruger johannesburg 南非 开普敦 克鲁格'),
    _entry('非洲 · 纳米比亚 / 博茨瓦纳', '非洲', '纳米比亚', 'NA', -22.9576, 18.4904, 'namibia botswana na bw okavango etosha 纳米比亚 博茨瓦纳'),
    _entry('非洲 · 马达加斯加 / 乌干达 / 埃塞俄比亚', '非洲', '马达加斯加', 'MG', -18.7669, 46.8691, 'madagascar uganda ethiopia mg ug et 马达加斯加 乌干达 埃塞俄比亚'),
    _entry('非洲 · 埃及 / 摩洛哥', '非洲', '埃及', 'EG', 26.8206, 30.8025, 'egypt morocco eg ma cairo marrakech 埃及 摩洛哥'),
    _entry('非洲', '非洲', '', '', None, None, 'africa 非洲'),
    _entry('南极洲', '南极洲', '南极洲', 'AQ', -75.0, 0.0, 'antarctica south georgia 南极 南极洲'),
]

LOCATION_DISPLAY_LIST: list[str] = [item['display'] for item in LOCATION_CATALOG]

_CATALOG_BY_DISPLAY: dict[str, dict[str, Any]] = {item['display']: item for item in LOCATION_CATALOG}

# Chinese administrative / birding-spot cues for fallback region inference when free-typing Chinese places
_CN_PLACE_CUES = (
    '省', '市', '县', '区', '镇', '乡', '村', '湿地', '保护区', '公园', '水库',
    '湖', '湾', '滩', '岛', '江', '河', '山', '林场', '植物园', '森林',
)

_ONLINE_SEARCH_LOCK = threading.Lock()
_ONLINE_SEARCH_CACHE: dict[tuple[str, int], list[dict[str, Any]]] = {}


def empty_location() -> dict[str, Any]:
    return {
        'region': '未指定',
        'place': '',
        'lat': None,
        'lon': None,
        'country_code': '',
        'source': '手动',
    }


def normalize_location(loc: dict[str, Any] | None) -> dict[str, Any]:
    base = empty_location()
    if isinstance(loc, dict):
        base.update({k: v for k, v in loc.items() if k in base or k in ('province', 'city')})
    if not base.get('region'):
        base['region'] = '未指定'
    return base


def format_location(loc: dict[str, Any] | None) -> str:
    loc = normalize_location(loc)
    parts = []
    reg = str(loc.get('region') or '').strip()
    place = str(loc.get('place') or '').strip()
    if reg and reg != '未指定':
        parts.append(reg)
    if place and place != reg:
        parts.append(place)
    text = ' '.join(parts) if parts else '未指定'
    src = str(loc.get('source') or '').strip()
    if src and text != '未指定':
        text += f' [{src}]'
    return text


def format_location_search_text(loc: dict[str, Any] | None) -> str:
    """Format a location dictionary into a clean editable search-box string."""
    loc = normalize_location(loc)
    reg = str(loc.get('region') or '').strip()
    place = str(loc.get('place') or '').strip()
    if (not reg or reg == '未指定') and not place:
        return ''
    if place:
        # Match exact catalog display if available
        for item in LOCATION_CATALOG:
            if item['region'] == reg and item['place'] == place:
                return item['display']
        if reg and reg != '未指定' and reg not in place:
            return f'{reg} · {place}'
        return place
    return '' if reg == '未指定' else reg


def search_locations(query: str, limit: int = 14) -> list[dict[str, Any]]:
    """Search built-in global country & province/state catalog (with city/hotspot aliases)."""
    q = str(query or '').strip().lower()
    if not q:
        return [dict(item) for item in LOCATION_CATALOG[:limit]]

    tokens = [t for t in re.split(r'[\s·,/，、()（）\-]+', q) if t]
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, item in enumerate(LOCATION_CATALOG):
        haystack = ' '.join([
            item['display'],
            item['region'],
            item['place'],
            item['country_code'],
            item['aliases'],
        ]).lower()
        if all(tok in haystack for tok in tokens):
            score = 0
            place_low = item['place'].lower()
            disp_low = item['display'].lower()
            if q == place_low or q == item['region'].lower() or q == disp_low:
                score = 100
            elif place_low and q in place_low:
                score = 80
            elif q in disp_low:
                score = 60
            else:
                score = 40
            scored.append((-score, idx, item))

    scored.sort(key=lambda r: (r[0], r[1]))
    return [dict(r[2]) for r in scored[:limit]]


def _region_from_country_and_coords(cc: str, lat: float | None, lon: float | None) -> str:
    cc_u = str(cc or '').upper().strip()
    reg = _COUNTRY_CODE_TO_REGION.get(cc_u, '')
    if not reg and isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        reg = infer_region_from_coords(float(lat), float(lon))
    return reg or '其他'


def _dedup_join(parts: list[str], sep: str = ' ') -> str:
    out: list[str] = []
    for raw in parts:
        p = str(raw or '').strip()
        if not p:
            continue
        if any(p == existing or p in existing for existing in out):
            continue
        out.append(p)
    return sep.join(out)


def _parse_open_meteo_results(payload: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    rows = payload.get('results')
    if not isinstance(rows, list):
        return []
    entries: list[dict[str, Any]] = []
    seen_disp: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get('name') or '').strip()
        if not name:
            continue
        cc = str(row.get('country_code') or '').upper().strip()
        country = str(row.get('country') or '').strip()
        admin1 = str(row.get('admin1') or '').strip()
        admin2 = str(row.get('admin2') or '').strip()
        lat = row.get('latitude')
        lon = row.get('longitude')
        lat_f = round(float(lat), 5) if isinstance(lat, (int, float)) else None
        lon_f = round(float(lon), 5) if isinstance(lon, (int, float)) else None
        region = _region_from_country_and_coords(cc, lat_f, lon_f)

        if cc in ('CN', 'HK', 'MO', 'TW'):
            place = _dedup_join([admin1, admin2, name])
            display = f'{region} · {place}' if place and place != region else region
        else:
            place = _dedup_join([country, admin1, name])
            display = f'{region} · {place}' if place else region

        if display in seen_disp:
            continue
        seen_disp.add(display)
        entries.append(
            {
                'display': f'{display} [在线]',
                'region': region,
                'place': place,
                'country_code': cc,
                'lat': lat_f,
                'lon': lon_f,
                'source': '在线搜索',
            }
        )
        if len(entries) >= limit:
            break
    return entries


def _parse_nominatim_results(payload: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        return []
    entries: list[dict[str, Any]] = []
    seen_disp: set[str] = set()
    for row in payload:
        if not isinstance(row, dict):
            continue
        addr = row.get('address') if isinstance(row.get('address'), dict) else {}
        cc = str(addr.get('country_code') or '').upper().strip()
        country = str(addr.get('country') or '').strip()
        state = str(addr.get('state') or addr.get('province') or addr.get('region') or '').strip()
        city = str(addr.get('city') or addr.get('town') or addr.get('county') or addr.get('district') or '').strip()
        name = str(row.get('name') or '').strip()
        if not name:
            disp_raw = str(row.get('display_name') or '').strip()
            name = disp_raw.split(',')[0].strip() if disp_raw else ''
        try:
            lat_f = round(float(row['lat']), 5) if row.get('lat') is not None else None
            lon_f = round(float(row['lon']), 5) if row.get('lon') is not None else None
        except (TypeError, ValueError):
            lat_f, lon_f = None, None
        region = _region_from_country_and_coords(cc, lat_f, lon_f)

        if cc in ('CN', 'HK', 'MO', 'TW'):
            place = _dedup_join([state, city, name])
            display = f'{region} · {place}' if place and place != region else region
        else:
            place = _dedup_join([country, state, city, name])
            display = f'{region} · {place}' if place else region

        if not place or display in seen_disp:
            continue
        seen_disp.add(display)
        entries.append(
            {
                'display': f'{display} [在线]',
                'region': region,
                'place': place,
                'country_code': cc,
                'lat': lat_f,
                'lon': lon_f,
                'source': '在线搜索',
            }
        )
        if len(entries) >= limit:
            break
    return entries


def search_locations_online(
    query: str,
    limit: int = 8,
    timeout: float = 5.0,
    fetcher=None,
) -> list[dict[str, Any]]:
    """Search global places (counties, districts, towns, wetlands, parks) via free geocoding APIs.

    Primary: Open-Meteo Geocoding API (fast, Chinese/English, no API key).
    Fallback: OpenStreetMap Nominatim (covers wetlands, parks, nature reserves worldwide).
    """
    raw = str(query or '').strip()
    if len(raw) < 2:
        return []

    cache_key = (raw.casefold(), int(limit))
    if fetcher is None:
        with _ONLINE_SEARCH_LOCK:
            cached = _ONLINE_SEARCH_CACHE.get(cache_key)
            if cached is not None:
                return [dict(x) for x in cached]

    fetch = fetcher or _fetch_json
    encoded = urllib.parse.quote(raw)
    endpoints = [
        (
            f'https://geocoding-api.open-meteo.com/v1/search?name={encoded}&count={int(limit)}&language=zh&format=json',
            _parse_open_meteo_results,
        ),
        (
            f'https://nominatim.openstreetmap.org/search?q={encoded}&format=jsonv2&addressdetails=1&accept-language=zh-CN,en&limit={int(limit)}',
            _parse_nominatim_results,
        ),
    ]

    errors: list[str] = []
    any_succeeded = False
    for url, parser in endpoints:
        try:
            payload = fetch(url, timeout)
            any_succeeded = True
            results = parser(payload, int(limit))
            if results:
                if fetcher is None:
                    with _ONLINE_SEARCH_LOCK:
                        _ONLINE_SEARCH_CACHE[cache_key] = [dict(x) for x in results]
                return results
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, TypeError) as exc:
            errors.append(str(exc))

    if any_succeeded:
        return []
    raise RuntimeError(f'在线搜索地点失败（请检查网络，或直接从离线省级列表选择）：{"; ".join(errors[:2])}')


def resolve_location_query(
    query: str,
    fallback_region: str = '未指定',
    source: str = '手动',
) -> dict[str, Any]:
    """Resolve free-typed or catalog-selected region/country/province/place text into a normalized location dict."""
    raw = str(query or '').strip()
    if not raw or raw in ('未指定', '全球', '不限') or raw.startswith('未指定（'):
        return empty_location()

    # Strip display suffix like " [在线]" if user re-submitted formatted online string
    cleaned_raw = re.sub(r'\s*\[在线\]\s*$', '', raw).strip()

    # 1. Exact catalog display match
    exact = _CATALOG_BY_DISPLAY.get(cleaned_raw)
    if exact is not None:
        return {
            'region': exact['region'],
            'place': exact['place'],
            'lat': exact['lat'],
            'lon': exact['lon'],
            'country_code': exact['country_code'],
            'source': source,
        }

    # 2. Direct match on REGIONS name
    if cleaned_raw in REGIONS:
        cc = REGION_TO_EBIRD_CODE.get(cleaned_raw, '')
        return {
            'region': cleaned_raw,
            'place': '',
            'lat': None,
            'lon': None,
            'country_code': cc,
            'source': source,
        }

    # 3. Direct catalog search (handles e.g. "江苏省", "盐城", "青海湖", "日本", "UK", "深圳湾", "东京")
    matches = search_locations(cleaned_raw, limit=3)
    if matches:
        best = matches[0]
        place_text = best['place']
        if not place_text:
            place_text = '' if cleaned_raw == best['region'] else cleaned_raw
        elif cleaned_raw.lower() not in (best['place'].lower(), best['display'].lower()):
            cleaned = re.sub(r'^' + re.escape(best['region']) + r'[\s·\-]+', '', cleaned_raw).strip()
            if len(cleaned) >= 2 and cleaned.upper() != best['country_code']:
                place_text = cleaned
        return {
            'region': best['region'],
            'place': place_text,
            'lat': best['lat'],
            'lon': best['lon'],
            'country_code': best['country_code'],
            'source': source,
        }

    # 4. Partial keyword match inside longer user input (e.g. "江苏省盐城市条子泥湿地" or "Japan Hokkaido")
    raw_low = cleaned_raw.lower()
    best_partial: tuple[int, dict[str, Any]] | None = None
    for item in LOCATION_CATALOG:
        if item['region'] == '未指定':
            continue
        keys = [k for k in re.split(r'[\s·,/，、()（）]+', (item['place'] + ' ' + item['aliases']).lower()) if len(k) >= 2]
        for kw in keys:
            if kw in raw_low:
                weight = len(kw) * (2 if any('\u4e00' <= ch <= '\u9fff' for ch in kw) else 1)
                if best_partial is None or weight > best_partial[0]:
                    best_partial = (weight, item)

    if best_partial is not None:
        matched = best_partial[1]
        cleaned = re.sub(r'^' + re.escape(matched['region']) + r'[\s·\-]+', '', cleaned_raw).strip()
        return {
            'region': matched['region'],
            'place': cleaned or matched['place'],
            'lat': matched['lat'],
            'lon': matched['lon'],
            'country_code': matched['country_code'],
            'source': source,
        }

    # 5. Fallback for completely unknown custom place names
    inferred_region = fallback_region if fallback_region in REGIONS else '未指定'
    if inferred_region == '未指定':
        if any(cue in cleaned_raw for cue in _CN_PLACE_CUES):
            inferred_region = '中国大陆'
        else:
            inferred_region = '其他'
    return {
        'region': inferred_region,
        'place': cleaned_raw,
        'lat': None,
        'lon': None,
        'country_code': REGION_TO_EBIRD_CODE.get(inferred_region, ''),
        'source': source,
    }


def infer_region_from_coords(lat: float, lon: float) -> str:
    """Coarse bounding-box mapping from WGS-84 coordinates to a birding region."""
    if 22.13 <= lat <= 22.58 and 113.80 <= lon <= 114.45:
        return '中国香港'
    if 22.10 <= lat <= 22.22 and 113.52 <= lon <= 113.60:
        return '中国澳门'
    if 21.85 <= lat <= 25.35 and 119.30 <= lon <= 122.05:
        return '中国台湾'
    if 18.0 <= lat <= 53.6 and 73.5 <= lon <= 135.1:
        return '中国大陆'
    if 24.0 <= lat <= 46.0 and 122.5 <= lon <= 146.5:
        return '东亚（日韩等）'
    if -11.0 <= lat <= 23.5 and 92.0 <= lon <= 141.0:
        return '东南亚'
    if 5.0 <= lat <= 37.0 and 60.5 <= lon <= 97.5:
        return '南亚'
    if 35.0 <= lat <= 71.5 and -25.0 <= lon <= 60.0:
        return '欧洲'
    if -35.5 <= lat <= 37.5 and -18.0 <= lon <= 52.0:
        return '非洲'
    if 14.0 <= lat <= 72.0 and -168.0 <= lon <= -52.0:
        return '北美洲'
    if -56.0 <= lat <= 14.0 and -82.0 <= lon <= -34.0:
        return '南美洲'
    if -48.0 <= lat <= -10.0 and 112.0 <= lon <= 180.0:
        return '大洋洲'
    if lat <= -60.0:
        return '南极洲'
    return '其他'


def location_to_realm(loc: dict[str, Any] | None) -> str:
    if not isinstance(loc, dict):
        return ''
    region = loc.get('region', '')
    if region in REGION_TO_REALM:
        return REGION_TO_REALM[region]
    lat, lon = loc.get('lat'), loc.get('lon')
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        inferred = infer_region_from_coords(float(lat), float(lon))
        return REGION_TO_REALM.get(inferred, '')
    # Also resolve from place/country_code if region was left blank/other
    place = str(loc.get('place') or '').strip()
    if place:
        resolved = resolve_location_query(place)
        return REGION_TO_REALM.get(resolved.get('region', ''), '')
    return ''


_MIDDLE_EAST_CCS = frozenset({'AE', 'SA', 'OM', 'QA', 'BH', 'KW', 'YE', 'IQ', 'IR', 'IL', 'JO', 'LB', 'SY', 'PS'})
_CENTRAL_ASIA_CCS = frozenset({'KZ', 'UZ', 'TM', 'KG', 'TJ', 'AF'})


def location_to_species_realm(loc: dict[str, Any] | None) -> str:
    """Resolve fine-grained IOC species-range realm (strictly separating CN/TW/JP/KR/ME/CA)."""
    if not isinstance(loc, dict):
        return ''
    region = str(loc.get('region') or '').strip()
    cc = str(loc.get('country_code') or '').upper().strip()
    place = str(loc.get('place') or '').lower()
    if region == '中国台湾' or cc == 'TW' or '台湾' in place or 'taiwan' in place:
        return 'taiwan'
    if cc == 'JP' or '日本' in place or 'japan' in place:
        return 'japan'
    if cc in ('KR', 'KP') or '韩国' in place or '朝鲜' in place or 'korea' in place:
        return 'korea'
    if cc in _MIDDLE_EAST_CCS:
        return 'middle_east'
    if cc in _CENTRAL_ASIA_CCS:
        return 'central_asia'
    if region == '东亚（日韩等）' and cc not in ('CN', 'HK', 'MO'):
        return 'east_asia_other'
    return location_to_realm(loc)


def realm_display_name(realm: str) -> str:
    return REALM_DISPLAY_NAMES.get(realm or '', '全球鸟种库（不做地区加权）')


def location_to_dongniao_area(loc: dict[str, Any] | None) -> str:
    if not isinstance(loc, dict):
        return 'WORLD'
    cc = str(loc.get('country_code', '')).upper().strip()
    if cc in ('CN', 'HK', 'MO', 'TW', 'US', 'AU', 'GB', 'JP', 'KR', 'CA'):
        return cc
    region = loc.get('region', '')
    return REGION_TO_DONGNIAO_AREA.get(region, 'WORLD')


def location_to_ebird_region(loc: dict[str, Any] | None) -> str:
    """Return an official eBird API 2.0 country/region code when resolvable, else ''."""
    if not isinstance(loc, dict):
        return ''
    cc = str(loc.get('country_code', '')).upper().strip()
    if len(cc) == 2 and cc.isalpha():
        return cc
    region = loc.get('region', '')
    return REGION_TO_EBIRD_CODE.get(region, '')


def parse_coordinates(text: str) -> tuple[float | None, float | None]:
    """Parse ``"22.5431, 114.0579"`` or ``"22.5431 114.0579"`` into ``(lat, lon)``."""
    raw = str(text or '').strip().replace('，', ',')
    if not raw:
        return None, None
    parts = [p.strip() for p in (raw.split(',') if ',' in raw else raw.split())]
    if len(parts) != 2:
        raise ValueError('经纬度格式应为 "纬度, 经度"，例如：22.5431, 114.0579')
    lat, lon = float(parts[0]), float(parts[1])
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError('纬度需在 [-90, 90]、经度需在 [-180, 180] 之间。')
    return round(lat, 6), round(lon, 6)


def _fetch_json(url: str, timeout: float = 6.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'BirdCull/2.4 (Desktop Wildlife Photo Culling)'},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def detect_location_by_ip(
    timeout: float = 6.0,
    fetcher=None,
) -> dict[str, Any]:
    """Opt-in IP geolocation using public HTTPS endpoints (no API key required).

    Returns a normalized location dictionary with ``source='IP 定位'``.
    Raises ``RuntimeError`` with a user-friendly message if offline or blocked.
    """
    fetch = fetcher or _fetch_json
    errors: list[str] = []

    endpoints = [
        'https://ipwho.is/',
        'https://ipapi.co/json/',
    ]
    for url in endpoints:
        try:
            data = fetch(url, timeout)
            if not isinstance(data, dict):
                continue
            if data.get('success') is False or data.get('error'):
                errors.append(str(data.get('message') or data.get('reason') or 'service rejected'))
                continue
            cc = str(data.get('country_code') or data.get('country') or '').upper().strip()
            region_name = str(data.get('region') or '').strip()
            city = str(data.get('city') or '').strip()
            lat = data.get('latitude')
            lon = data.get('longitude')
            lat_f = round(float(lat), 5) if lat is not None else None
            lon_f = round(float(lon), 5) if lon is not None else None

            region = _region_from_country_and_coords(cc, lat_f, lon_f)
            place = _dedup_join([region_name, city])
            return {
                'region': region,
                'place': place,
                'lat': lat_f,
                'lon': lon_f,
                'country_code': cc,
                'source': 'IP 定位',
            }
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, TypeError) as exc:
            errors.append(str(exc))

    raise RuntimeError(f'IP 定位失败（请检查网络连接或使用搜索框选择地区）：{"; ".join(errors[:2])}')


def detect_local_location_offline(
    *,
    tz_name: str | None = None,
    utc_offset_hours: float | None = None,
    sys_locale: str | None = None,
) -> dict[str, Any]:
    """Infer a sensible offline default local shooting location from OS timezone and locale.

    Provides an instant 0ms local default for screenshot recognition even when offline
    or before background IP geolocation finishes refining to city/province precision.
    """
    import datetime as _dt
    import locale as _locale
    import time as _time

    if tz_name is None:
        now_local = _dt.datetime.now().astimezone()
        tz_obj = now_local.tzinfo
        tz_parts = [
            str(getattr(tz_obj, 'key', '') or ''),
            str(now_local.tzname() or ''),
            *(_time.tzname or ()),
        ]
        tz_raw = ' '.join(p for p in tz_parts if p).strip()
    else:
        tz_raw = str(tz_name).strip()

    if utc_offset_hours is None:
        try:
            off = _dt.datetime.now().astimezone().utcoffset()
            utc_offset_hours = (off.total_seconds() / 3600.0) if off is not None else None
        except Exception:
            utc_offset_hours = None

    if sys_locale is None:
        try:
            loc_pair = _locale.getlocale()
            sys_locale = str((loc_pair[0] if loc_pair else '') or '')
        except Exception:
            sys_locale = ''

    tz_low = tz_raw.lower()
    loc_low = str(sys_locale or '').lower().replace('-', '_')

    def _make(region: str, place: str, cc: str) -> dict[str, Any]:
        return normalize_location({
            'region': region,
            'place': place,
            'country_code': cc,
            'source': '本地默认',
        })

    # Specific East Asian timezones & locales first (most accurate)
    if any(k in tz_low for k in ('tokyo', 'osaka', 'japan', 'jst')):
        return _make('东亚（日韩等）', '日本', 'JP')
    if any(k in tz_low for k in ('seoul', 'korea', 'kst')):
        return _make('东亚（日韩等）', '韩国', 'KR')
    if any(k in tz_low for k in ('taipei', 'taiwan')) or 'zh_tw' in loc_low:
        return _make('中国台湾', '中国台湾', 'TW')
    if any(k in tz_low for k in ('hong_kong', 'hong kong', 'hkt')) or 'zh_hk' in loc_low:
        return _make('中国香港', '中国香港', 'HK')
    if any(k in tz_low for k in ('macau', 'macao')) or 'zh_mo' in loc_low:
        return _make('中国澳门', '中国澳门', 'MO')
    if any(k in tz_low for k in ('shanghai', 'chongqing', 'beijing', 'urumqi', 'harbin', 'china standard', '中国标准')):
        return _make('中国大陆', '中国大陆', 'CN')

    # Southeast / South Asia
    if any(k in tz_low for k in ('singapore', 'kuala_lumpur', 'bangkok', 'ho_chi_minh', 'saigon', 'jakarta', 'manila', 'yangon')):
        return _make('东南亚', '东南亚', '')
    if any(k in tz_low for k in ('kolkata', 'calcutta', 'india', 'kathmandu', 'colombo', 'dhaka', 'karachi')):
        return _make('南亚', '南亚', '')

    # Oceania
    if any(k in tz_low for k in ('australia', 'sydney', 'melbourne', 'brisbane', 'perth', 'auckland', 'aest', 'aedt', 'nzst')):
        return _make('大洋洲', '澳大利亚' if 'auckland' not in tz_low and 'nz' not in tz_low else '新西兰', 'AU' if 'auckland' not in tz_low and 'nz' not in tz_low else 'NZ')

    # Americas (distinguish South vs North America)
    if any(k in tz_low for k in ('sao_paulo', 'buenos_aires', 'santiago', 'lima', 'bogota', 'caracas', 'montevideo', 'quito')):
        return _make('南美洲', '南美洲', '')
    if any(k in tz_low for k in ('america/', 'pacific standard', 'pacific daylight', 'eastern standard', 'eastern daylight', 'central standard', 'mountain standard', 'pst', 'pdt', 'est', 'edt', 'mst', 'mdt')):
        return _make('北美洲', '北美洲', 'US')

    # Europe & Africa
    if any(k in tz_low for k in ('europe/', 'london', 'paris', 'berlin', 'madrid', 'rome', 'amsterdam', 'zurich', 'cet', 'cest', 'bst', 'wet')):
        return _make('欧洲', '欧洲', '')
    if 'africa/' in tz_low:
        return _make('非洲', '非洲', '')

    # Locale hints when TZ is generic (e.g. UTC or bare Windows abbreviations)
    if 'zh_cn' in loc_low or 'chinese (simplified)' in loc_low:
        return _make('中国大陆', '中国大陆', 'CN')
    if 'ja_jp' in loc_low or 'japanese' in loc_low:
        return _make('东亚（日韩等）', '日本', 'JP')
    if 'ko_kr' in loc_low or 'korean' in loc_low:
        return _make('东亚（日韩等）', '韩国', 'KR')

    # Offset fallback
    if utc_offset_hours is not None:
        if abs(utc_offset_hours - 8.0) < 0.25:
            return _make('中国大陆', '中国大陆', 'CN')
        if abs(utc_offset_hours - 9.0) < 0.25:
            return _make('东亚（日韩等）', '日本', 'JP')
        if -9.0 <= utc_offset_hours <= -4.0:
            return _make('北美洲', '北美洲', 'US')
        if 0.0 <= utc_offset_hours <= 3.0:
            return _make('欧洲', '欧洲', '')
        if 9.5 <= utc_offset_hours <= 13.0:
            return _make('大洋洲', '澳大利亚', 'AU')

    return _make('中国大陆', '中国大陆', 'CN')


def season_label_for_month(month: int, lat: float | None = None) -> str:
    """Return a concise Chinese meteorological season label adjusted for hemisphere."""
    m = max(1, min(12, int(month)))
    southern = isinstance(lat, (int, float)) and float(lat) < 0.0
    if m in (3, 4, 5):
        return '秋季' if southern else '春季'
    if m in (6, 7, 8):
        return '冬季' if southern else '夏季'
    if m in (9, 10, 11):
        return '春季' if southern else '秋季'
    return '夏季' if southern else '冬季'

