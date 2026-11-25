"""Shooting location customization: searchable region/country/place catalog, opt-in IP lookup, and EXIF GPS."""
from __future__ import annotations

import json
import re
import urllib.error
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

# Quick region presets for common China / East Asia / global birding hotspots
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
    'east_asia': '东亚物种分布库',
    'taiwan': '东亚 / 中国台湾物种分布库',
    'japan': '东亚 / 日本物种分布库',
    'southeast_asia': '东南亚物种分布库',
    'south_asia': '南亚物种分布库',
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
    'CN': '中国大陆',
    'HK': '中国香港',
    'MO': '中国澳门',
    'TW': '中国台湾',
    'JP': '东亚（日韩等）',
    'KR': '东亚（日韩等）',
    'MN': '东亚（日韩等）',
    'SG': '东南亚',
    'MY': '东南亚',
    'TH': '东南亚',
    'VN': '东南亚',
    'ID': '东南亚',
    'PH': '东南亚',
    'MM': '东南亚',
    'KH': '东南亚',
    'LA': '东南亚',
    'IN': '南亚',
    'NP': '南亚',
    'LK': '南亚',
    'PK': '南亚',
    'BD': '南亚',
    'BT': '南亚',
    'US': '北美洲',
    'CA': '北美洲',
    'MX': '北美洲',
    'CR': '北美洲',
    'BR': '南美洲',
    'AR': '南美洲',
    'CL': '南美洲',
    'CO': '南美洲',
    'PE': '南美洲',
    'EC': '南美洲',
    'AU': '大洋洲',
    'NZ': '大洋洲',
    'GB': '欧洲',
    'DE': '欧洲',
    'FR': '欧洲',
    'IT': '欧洲',
    'ES': '欧洲',
    'NL': '欧洲',
    'SE': '欧洲',
    'NO': '欧洲',
    'FI': '欧洲',
    'IS': '欧洲',
    'CH': '欧洲',
    'AT': '欧洲',
    'PL': '欧洲',
    'RU': '欧洲',
    'ZA': '非洲',
    'KE': '非洲',
    'TZ': '非洲',
    'EG': '非洲',
    'MA': '非洲',
    'NA': '非洲',
    'BW': '非洲',
    'MG': '非洲',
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


# Offline searchable catalog of Chinese provinces/cities/birding wetlands + global countries & regions.
# Built-in center coordinates power optional eBird 50km checklists silently without asking users to enter lat/lon.
LOCATION_CATALOG: list[dict[str, Any]] = [
    # ---- Broad regions ----
    _entry('未指定（全球鸟种库，不按地区加权）', '未指定', '', '', None, None, 'global worldwide all 全球 不限 未指定'),
    _entry('中国大陆', '中国大陆', '', 'CN', None, None, 'china mainland cn zhongguo 中国'),
    _entry('中国香港', '中国香港', '香港', 'HK', 22.3193, 114.1694, 'hong kong hk xianggang'),
    _entry('中国香港 · 米埔自然保护区', '中国香港', '米埔自然保护区', 'HK', 22.495, 114.038, 'mai po maipo mipu hong kong hk 米埔'),
    _entry('中国澳门', '中国澳门', '澳门', 'MO', 22.1987, 113.5439, 'macau macao mo aomen 路氹'),
    _entry('中国台湾', '中国台湾', '台湾', 'TW', 23.6978, 120.9605, 'taiwan tw 台北 台南 阿里山 大雪山 七股'),
    _entry('中国台湾 · 台北 / 关渡', '中国台湾', '台北', 'TW', 25.033, 121.565, 'taipei guandu tw 台北 关渡'),
    _entry('中国台湾 · 台南七股湿地', '中国台湾', '台南七股', 'TW', 23.145, 120.11, 'tainan qigu tw 台南 七股'),
    # ---- Famous Chinese coastal wetlands & municipalities ----
    _entry('中国大陆 · 江苏 盐城（条子泥 / 丹顶鹤湿地）', '中国大陆', '江苏 盐城', 'CN', 33.3474, 120.1636, 'yancheng tiaozini jiangsu 盐城 条子泥 东台 大丰 丹顶鹤 江苏'),
    _entry('中国大陆 · 上海（崇明东滩 / 南汇东滩）', '中国大陆', '上海', 'CN', 31.2304, 121.4737, 'shanghai chongming dongtan nanhui 上海 崇明 东滩 南汇'),
    _entry('中国大陆 · 北京（野鸭湖 / 奥森 / 密云）', '中国大陆', '北京', 'CN', 39.9042, 116.4074, 'beijing yeyahu miyun 北京 野鸭湖 延庆 密云 奥森 圆明园'),
    _entry('中国大陆 · 天津（北大港 / 七里海湿地）', '中国大陆', '天津', 'CN', 39.0842, 117.2009, 'tianjin beidagang qilihai 天津 北大港 七里海'),
    _entry('中国大陆 · 广东 深圳（深圳湾 / 福田红树林）', '中国大陆', '深圳', 'CN', 22.5228, 113.9445, 'shenzhen bay futian guangdong 深圳 深圳湾 福田 红树林 广东'),
    _entry('中国大陆 · 广东 广州（南沙湿地 / 白云山）', '中国大陆', '广州', 'CN', 23.1291, 113.2644, 'guangzhou nansha guangdong 广州 南沙 海珠湿地 广东'),
    _entry('中国大陆 · 广东 珠海 / 湛江', '中国大陆', '广东 珠海', 'CN', 22.271, 113.5767, 'zhuhai zhanjiang guangdong 珠海 湛江 雷州 广东'),
    _entry('中国大陆 · 江苏 南京 / 苏州 / 连云港', '中国大陆', '江苏 南京', 'CN', 32.0603, 118.7969, 'nanjing suzhou wuxi lianyungang jiangsu 南京 苏州 无锡 连云港 太湖 江苏'),
    _entry('中国大陆 · 浙江 杭州（西溪湿地 / 钱塘江）', '中国大陆', '浙江 杭州', 'CN', 30.2741, 120.1551, 'hangzhou xixi zhejiang 杭州 西溪 浙江'),
    _entry('中国大陆 · 浙江 宁波 / 舟山 / 温州', '中国大陆', '浙江 宁波', 'CN', 29.8683, 121.544, 'ningbo zhoushan wenzhou hangzhouwan zhejiang 宁波 舟山 温州 杭州湾 浙江'),
    _entry('中国大陆 · 福建 福州（闽江河口湿地）', '中国大陆', '福建 福州', 'CN', 26.0745, 119.2965, 'fuzhou minjiang fujian 福州 闽江 河口 福建'),
    _entry('中国大陆 · 福建 厦门 / 明溪', '中国大陆', '福建 厦门', 'CN', 24.4798, 118.0894, 'xiamen mingxi fujian 厦门 明溪 福建'),
    _entry('中国大陆 · 山东 东营（黄河口湿地）', '中国大陆', '山东 东营', 'CN', 37.75, 118.98, 'dongying yellow river shandong 东营 黄河口 山东'),
    _entry('中国大陆 · 山东 青岛 / 荣成（天鹅湖）', '中国大陆', '山东 青岛', 'CN', 36.0671, 120.3826, 'qingdao rongcheng weihai yantai shandong 青岛 荣成 威海 烟台 天鹅湖 山东'),
    _entry('中国大陆 · 河北 秦皇岛（北戴河）', '中国大陆', '河北 北戴河', 'CN', 39.835, 119.486, 'beidaihe qinhuangdao hebei 北戴河 秦皇岛 河北'),
    _entry('中国大陆 · 河北 衡水湖 / 曹妃甸 / 石家庄', '中国大陆', '河北 衡水湖', 'CN', 37.65, 115.62, 'hengshui caofeidian shijiazhuang tangshan hebei 衡水湖 曹妃甸 唐山 石家庄 河北'),
    _entry('中国大陆 · 辽宁 丹东（鸭绿江口湿地）', '中国大陆', '辽宁 丹东', 'CN', 39.85, 124.15, 'dandong yalu liaoning 丹东 鸭绿江口 辽宁'),
    _entry('中国大陆 · 辽宁 盘锦（辽河口）/ 大连', '中国大陆', '辽宁 盘锦', 'CN', 41.12, 122.07, 'panjin dalian shenyang liaoning 盘锦 辽河口 大连 沈阳 辽宁'),
    _entry('中国大陆 · 吉林 向海 / 莫莫格 / 长春', '中国大陆', '吉林 向海', 'CN', 45.02, 122.3, 'xianghai momoge changchun jilin 向海 莫莫格 长春 吉林'),
    _entry('中国大陆 · 黑龙江 扎龙 / 兴凯湖 / 哈尔滨', '中国大陆', '黑龙江 扎龙', 'CN', 47.2, 124.22, 'zhalong xingkai harbin qiqihar heilongjiang 扎龙 兴凯湖 齐齐哈尔 哈尔滨 黑龙江'),
    _entry('中国大陆 · 内蒙古 呼伦贝尔 / 达里湖 / 呼和浩特', '中国大陆', '内蒙古 呼伦贝尔', 'CN', 49.21, 119.76, 'hulunbuir dali hohhot neimenggu inner mongolia 呼伦贝尔 达里湖 乌梁素海 呼和浩特 内蒙古'),
    _entry('中国大陆 · 江西 鄱阳湖 / 南昌 / 婺源', '中国大陆', '江西 鄱阳湖', 'CN', 29.05, 116.28, 'poyang nanchang wuyuan jiangxi 鄱阳湖 南昌 婺源 江西'),
    _entry('中国大陆 · 湖南 洞庭湖 / 长沙', '中国大陆', '湖南 洞庭湖', 'CN', 29.32, 112.95, 'dongting changsha yueyang hunan 洞庭湖 岳阳 长沙 湖南'),
    _entry('中国大陆 · 湖北 武汉（沉湖 / 府河湿地）', '中国大陆', '湖北 武汉', 'CN', 30.5928, 114.3055, 'wuhan chenhu hubei 武汉 沉湖 府河 湖北'),
    _entry('中国大陆 · 安徽 升金湖 / 合肥', '中国大陆', '安徽 升金湖', 'CN', 30.38, 117.08, 'shengjin hefei anhui 升金湖 合肥 安徽'),
    _entry('中国大陆 · 河南 董寨 / 郑州 / 三门峡', '中国大陆', '河南 郑州', 'CN', 34.7466, 113.6253, 'dongzhai zhengzhou sanmenxia henan 董寨 郑州 三门峡 河南'),
    _entry('中国大陆 · 山西 运城盐湖 / 太原', '中国大陆', '山西 运城', 'CN', 35.02, 111.0, 'yuncheng taiyuan shanxi 运城 盐湖 太原 山西'),
    _entry('中国大陆 · 陕西 西安 / 洋县（朱鹮保护区）/ 秦岭', '中国大陆', '陕西 秦岭', 'CN', 33.22, 107.55, 'xian yangxian qinling shaanxi 西安 洋县 朱鹮 秦岭 汉中 陕西'),
    _entry('中国大陆 · 云南 昆明（滇池）', '中国大陆', '云南 昆明', 'CN', 25.0389, 102.7183, 'kunming dianchi yunnan 昆明 滇池 云南'),
    _entry('中国大陆 · 云南 保山（高黎贡山 / 百花岭）', '中国大陆', '云南 高黎贡山', 'CN', 25.3, 98.8, 'gaoligong baihualing baoshan yunnan 高黎贡山 百花岭 保山 腾冲 云南'),
    _entry('中国大陆 · 云南 盈江 / 西双版纳 / 大理 / 香格里拉', '中国大陆', '云南 盈江', 'CN', 24.71, 97.93, 'yingjiang xishuangbanna dali lijiang shangrila yunnan 盈江 西双版纳 大理 丽江 洱海 香格里拉 云南'),
    _entry('中国大陆 · 四川 成都 / 雅安 / 龙泉山', '中国大陆', '四川 成都', 'CN', 30.5728, 104.0668, 'chengdu yaan sichuan 成都 雅安 青龙湖 龙泉山 四川'),
    _entry('中国大陆 · 四川 若尔盖 / 唐家河 / 卧龙 / 甘孜', '中国大陆', '四川 若尔盖', 'CN', 33.58, 102.96, 'ruoergai zoige tangjiahe wolong ganzi sichuan 若尔盖 唐家河 卧龙 甘孜 阿坝 四川'),
    _entry('中国大陆 · 重庆', '中国大陆', '重庆', 'CN', 29.563, 106.5516, 'chongqing 重庆 梁平'),
    _entry('中国大陆 · 贵州 草海 / 贵阳', '中国大陆', '贵州 草海', 'CN', 26.85, 104.24, 'caohai guiyang guizhou 草海 威宁 贵阳 贵州'),
    _entry('中国大陆 · 广西 弄岗 / 北海 / 南宁', '中国大陆', '广西 弄岗', 'CN', 22.47, 106.95, 'nonggang beihai nanning guangxi 弄岗 北海 涠洲岛 南宁 广西'),
    _entry('中国大陆 · 海南 霸王岭 / 尖峰岭 / 海口 / 三亚', '中国大陆', '海南', 'CN', 19.1, 109.1, 'hainan bawangling jianfengling haikou sanya 海南 霸王岭 尖峰岭 海口 三亚 东寨港'),
    _entry('中国大陆 · 青海 青海湖 / 西宁 / 三江源 / 玉树', '中国大陆', '青海湖', 'CN', 36.89, 100.2, 'qinghai lake xining yushu 青海 青海湖 西宁 玉树 三江源 柴达木'),
    _entry('中国大陆 · 西藏 拉萨 / 林芝 / 雅鲁藏布江', '中国大陆', '西藏 拉萨', 'CN', 29.65, 91.13, 'tibet xizang lhasa nyingchi linzhi 西藏 拉萨 林芝 墨脱 纳木错'),
    _entry('中国大陆 · 新疆 乌鲁木齐 / 阿勒泰 / 巴音布鲁克 / 喀什', '中国大陆', '新疆', 'CN', 43.8256, 87.6168, 'xinjiang urumqi altay kashgar ili bayanbulak 新疆 乌鲁木齐 阿勒泰 喀什 伊犁 巴音布鲁克 赛里木湖'),
    _entry('中国大陆 · 甘肃 兰州 / 张掖 / 甘南 / 敦煌', '中国大陆', '甘肃', 'CN', 36.0611, 103.8343, 'gansu lanzhou zhangye gannan dunhuang 甘肃 兰州 张掖 甘南 敦煌'),
    _entry('中国大陆 · 宁夏 银川 / 沙湖', '中国大陆', '宁夏 银川', 'CN', 38.4872, 106.2309, 'ningxia yinchuan shahu 宁夏 银川 沙湖'),
    # ---- East Asia (outside China) ----
    _entry('东亚 · 日本（东京 / 北海道 / 九州 / 冲绳）', '东亚（日韩等）', '日本', 'JP', 35.6762, 139.6503, 'japan jp tokyo hokkaido kyushu okinawa osaka kyoto 日本 东京 北海道 九州 冲绳 大阪 京都'),
    _entry('东亚 · 韩国（首尔 / 济州岛 / 顺天湾）', '东亚（日韩等）', '韩国', 'KR', 37.5665, 126.978, 'korea south korea kr seoul jeju suncheon 韩国 首尔 济州 顺天湾'),
    _entry('东亚 · 蒙古', '东亚（日韩等）', '蒙古', 'MN', 47.9184, 106.9177, 'mongolia mn ulaanbaatar 蒙古 乌兰巴托'),
    _entry('东亚（日韩等）', '东亚（日韩等）', '', '', None, None, 'east asia 东亚'),
    # ---- Southeast Asia ----
    _entry('东南亚 · 泰国（清迈 / 曼谷 / 岗卡章）', '东南亚', '泰国', 'TH', 13.7563, 100.5018, 'thailand th bangkok chiang mai doi inthanon 泰国 曼谷 清迈 因他暖'),
    _entry('东南亚 · 新加坡（双溪布洛湿地）', '东南亚', '新加坡', 'SG', 1.3521, 103.8198, 'singapore sg sungei buloh 新加坡 双溪布洛'),
    _entry('东南亚 · 马来西亚（沙巴 / 婆罗洲 / 吉隆坡）', '东南亚', '马来西亚', 'MY', 3.139, 101.6869, 'malaysia my sabah borneo kuala lumpur 马来西亚 沙巴 婆罗洲 吉隆坡'),
    _entry('东南亚 · 越南', '东南亚', '越南', 'VN', 21.0285, 105.8542, 'vietnam vn hanoi ho chi minh 越南 河内 胡志明'),
    _entry('东南亚 · 印度尼西亚（巴厘岛 / 苏门答腊 / 爪哇）', '东南亚', '印度尼西亚', 'ID', -6.2088, 106.8456, 'indonesia id bali java sumatra sulawesi 印尼 印度尼西亚 巴厘岛'),
    _entry('东南亚 · 菲律宾 / 缅甸 / 柬埔寨 / 老挝', '东南亚', '东南亚', 'PH', 14.5995, 120.9842, 'philippines myanmar cambodia laos 菲律宾 缅甸 柬埔寨 老挝 东南亚'),
    _entry('东南亚', '东南亚', '', '', None, None, 'southeast asia 东南亚'),
    # ---- South Asia ----
    _entry('南亚 · 印度', '南亚', '印度', 'IN', 28.6139, 77.209, 'india in delhi mumbai assam 印度'),
    _entry('南亚 · 尼泊尔 / 斯里兰卡 / 不丹', '南亚', '尼泊尔', 'NP', 27.7172, 85.324, 'nepal sri lanka bhutan pakistan bangladesh 尼泊尔 斯里兰卡 不丹 巴基斯坦 孟加拉 南亚'),
    _entry('南亚', '南亚', '', '', None, None, 'south asia 南亚'),
    # ---- Europe ----
    _entry('欧洲 · 英国（伦敦 / 苏格兰）', '欧洲', '英国', 'GB', 51.5072, -0.1276, 'uk united kingdom britain england scotland london gb 英国 伦敦 苏格兰'),
    _entry('欧洲 · 法国（巴黎 / 卡马格湿地）', '欧洲', '法国', 'FR', 48.8566, 2.3522, 'france fr paris camargue 法国 巴黎'),
    _entry('欧洲 · 德国（柏林 / 慕尼黑）', '欧洲', '德国', 'DE', 52.52, 13.405, 'germany de berlin munich 德国 柏林 慕尼黑'),
    _entry('欧洲 · 西班牙 / 葡萄牙 / 意大利', '欧洲', '西班牙', 'ES', 40.4168, -3.7038, 'spain portugal italy es pt it madrid rome 西班牙 葡萄牙 意大利'),
    _entry('欧洲 · 荷兰 / 瑞士 / 奥地利 / 波兰', '欧洲', '荷兰', 'NL', 52.3676, 4.9041, 'netherlands switzerland austria poland nl ch at pl 荷兰 瑞士 奥地利 波兰'),
    _entry('欧洲 · 北欧（挪威 / 瑞典 / 芬兰 / 冰岛）', '欧洲', '北欧', 'NO', 59.9139, 10.7522, 'norway sweden finland iceland denmark no se fi is 挪威 瑞典 芬兰 冰岛 丹麦 北欧'),
    _entry('欧洲 · 俄罗斯（莫斯科 / 欧洲部分）', '欧洲', '俄罗斯', 'RU', 55.7558, 37.6173, 'russia ru moscow 俄罗斯 莫斯科'),
    _entry('欧洲', '欧洲', '', '', None, None, 'europe eu 欧洲'),
    # ---- North America ----
    _entry('北美洲 · 美国（全国）', '北美洲', '美国', 'US', 39.8283, -98.5795, 'usa us united states america new york california florida texas alaska 美国 纽约 加州 佛罗里达 德州 阿拉斯加'),
    _entry('北美洲 · 加拿大（温哥华 / 多伦多）', '北美洲', '加拿大', 'CA', 49.2827, -123.1207, 'canada ca vancouver toronto 加拿大 温哥华 多伦多'),
    _entry('北美洲 · 墨西哥 / 哥斯达黎加', '北美洲', '墨西哥', 'MX', 19.4326, -99.1332, 'mexico costa rica panama mx cr 墨西哥 哥斯达黎加 中美洲'),
    _entry('北美洲', '北美洲', '', '', None, None, 'north america 北美 北美洲'),
    # ---- South America ----
    _entry('南美洲 · 巴西 / 哥伦比亚 / 秘鲁 / 厄瓜多尔', '南美洲', '南美洲', 'BR', -14.235, -51.9253, 'brazil colombia peru ecuador galapagos argentina chile br co pe ec ar cl 巴西 哥伦比亚 秘鲁 厄瓜多尔 加拉帕戈斯 阿根廷 智利 南美 南美洲'),
    _entry('南美洲', '南美洲', '', '', None, None, 'south america 南美 南美洲'),
    # ---- Oceania ----
    _entry('大洋洲 · 澳大利亚（悉尼 / 墨尔本 / 凯恩斯 / 塔斯马尼亚）', '大洋洲', '澳大利亚', 'AU', -33.8688, 151.2093, 'australia au sydney melbourne cairns tasmania 澳大利亚 澳洲 悉尼 墨尔本 凯恩斯 塔斯马尼亚'),
    _entry('大洋洲 · 新西兰（奥克兰 / 南岛）', '大洋洲', '新西兰', 'NZ', -36.8485, 174.7633, 'new zealand nz auckland 新西兰 奥克兰'),
    _entry('大洋洲', '大洋洲', '', '', None, None, 'oceania 大洋洲'),
    # ---- Africa & Antarctica ----
    _entry('非洲 · 肯尼亚 / 坦桑尼亚（东非）', '非洲', '肯尼亚', 'KE', -1.2921, 36.8219, 'kenya tanzania ke tz nairobi serengeti masai mara 肯尼亚 坦桑尼亚 东非'),
    _entry('非洲 · 南非 / 纳米比亚 / 埃及 / 摩洛哥 / 马达加斯加', '非洲', '南非', 'ZA', -33.9249, 18.4241, 'south africa namibia egypt morocco madagascar botswana za na eg ma mg bw 南非 纳米比亚 埃及 摩洛哥 马达加斯加 非洲'),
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


def search_locations(query: str, limit: int = 12) -> list[dict[str, Any]]:
    """Search built-in global countries, regions, Chinese provinces, cities, and birding hotspots."""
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


def resolve_location_query(
    query: str,
    fallback_region: str = '未指定',
    source: str = '手动',
) -> dict[str, Any]:
    """Resolve free-typed or catalog-selected region/country/place text into a normalized location dict."""
    raw = str(query or '').strip()
    if not raw or raw in ('未指定', '全球', '不限') or raw.startswith('未指定（'):
        return empty_location()

    # 1. Exact catalog display match
    exact = _CATALOG_BY_DISPLAY.get(raw)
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
    if raw in REGIONS:
        cc = REGION_TO_EBIRD_CODE.get(raw, '')
        return {
            'region': raw,
            'place': '',
            'lat': None,
            'lon': None,
            'country_code': cc,
            'source': source,
        }

    # 3. Direct catalog search (handles e.g. "盐城", "青海湖", "日本", "UK", "深圳湾", "东京")
    matches = search_locations(raw, limit=3)
    if matches:
        best = matches[0]
        # Preserve user's custom detail if they typed a specific sub-spot (e.g. "盐城条子泥"),
        # otherwise use the clean canonical place name from catalog.
        place_text = best['place']
        if not place_text:
            place_text = '' if raw == best['region'] else raw
        elif raw.lower() not in (best['place'].lower(), best['display'].lower()):
            # Strip redundant region prefix like "中国大陆 · 青海湖" -> "青海湖"
            cleaned = re.sub(r'^' + re.escape(best['region']) + r'[\s·\-]+', '', raw).strip()
            # Use user's typed text when it is a specific Chinese/English place name rather than a bare alias code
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
    raw_low = raw.lower()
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
        cleaned = re.sub(r'^' + re.escape(matched['region']) + r'[\s·\-]+', '', raw).strip()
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
        if any(cue in raw for cue in _CN_PLACE_CUES):
            inferred_region = '中国大陆'
        else:
            inferred_region = '其他'
    return {
        'region': inferred_region,
        'place': raw,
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


def location_to_species_realm(loc: dict[str, Any] | None) -> str:
    """Resolve fine-grained IOC species-range realm (distinguishing Taiwan/Japan island endemics)."""
    if not isinstance(loc, dict):
        return ''
    region = str(loc.get('region') or '').strip()
    cc = str(loc.get('country_code') or '').upper().strip()
    place = str(loc.get('place') or '').lower()
    if region == '中国台湾' or cc == 'TW' or '台湾' in place or 'taiwan' in place:
        return 'taiwan'
    if cc == 'JP' or '日本' in place or 'japan' in place:
        return 'japan'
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


def _fetch_json(url: str, timeout: float = 6.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'BirdCull/2.3 (Desktop Wildlife Photo Culling)'},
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

            region = _COUNTRY_CODE_TO_REGION.get(cc, '')
            if not region and lat_f is not None and lon_f is not None:
                region = infer_region_from_coords(lat_f, lon_f)
            if not region:
                region = '其他'

            place_parts = [p for p in (region_name, city) if p]
            # Deduplicate e.g. "Hong Kong Hong Kong"
            dedup_place: list[str] = []
            for p in place_parts:
                if p not in dedup_place:
                    dedup_place.append(p)
            place = ' '.join(dedup_place)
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
