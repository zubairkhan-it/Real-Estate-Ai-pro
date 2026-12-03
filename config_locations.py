"""
=============================================================================
PakEstate AI Pro Max: Real-Time Satellite GPS, Deep Learning & 
                      Universal Pakistan Property Valuation System
Module: config_locations.py
Description: Comprehensive Geographic & Market Valuation Registry for ALL 
             Pakistan Regions, with dedicated calibration for South Punjab 
             (D.G. Khan, Sakhi Sarwar, Rajanpur, Bahawalpur, Multan, Muzaffargarh, 
             Layyah, Kot Sultan, etc.), Metros, KPK, Sindh, and Balochistan.
=============================================================================
"""

import os
import math

# -----------------------------------------------------------------------------
# 1. LIVE API ENDPOINTS
# -----------------------------------------------------------------------------
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
OVERPASS_API_URL = "https://overpass-api.de/api/interpreter"
EXCHANGE_RATE_API_URL = "https://open.er-api.com/v6/latest/PKR"
OPEN_METEO_API_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_API_TIMEOUT = 10
DEFAULT_OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
DEFAULT_RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY", "")

# -----------------------------------------------------------------------------
# 2. REAL-WORLD PAKISTAN HOUSING SOCIETIES & REGIONAL GPS REGISTRY
# -----------------------------------------------------------------------------
# Pre-configured with exact real GPS coordinates, realistic base rate per Marla
# (in Lakhs PKR), base monthly rent per Marla (in PKR), and City Market Multiplier
# relative to Islamabad/Lahore Tier-1 baseline (1.0).

REAL_SOCIETIES_REGISTRY = {
    # =========================================================================
    # D.G. KHAN, SAKHI SARWAR, RAJANPUR & KOH-E-SULEMAN BELT (CRITICAL CALIBRATION)
    # =========================================================================
    "D.G. Khan - Model Town (Jampur / Airport Link)": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "Model Town D.G. Khan",
        "tier": "Prime/Posh",
        "latitude": 30.0620,
        "longitude": 70.6420,
        "base_rate_per_marla": 11.5,      # 5 Marla Plot: ~55-60 Lakhs
        "base_rent_per_marla": 1350,      # 5 Marla Rent: ~22k - 35k PKR
        "city_multiplier": 0.35,
        "description": "Premier planned residential enclave in D.G. Khan with paved boulevards and elite bungalows."
    },
    "D.G. Khan - Khayaban-e-Sarwar": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "Khayaban-e-Sarwar",
        "tier": "Prime/Posh",
        "latitude": 30.0680,
        "longitude": 70.6380,
        "base_rate_per_marla": 10.0,
        "base_rent_per_marla": 1250,
        "city_multiplier": 0.33,
        "description": "Upscale residential scheme adjacent to Commissioner Office and Medical College."
    },
    "D.G. Khan - New Defence Colony": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "New Defence D.G. Khan",
        "tier": "Mid-Tier",
        "latitude": 30.0450,
        "longitude": 70.6520,
        "base_rate_per_marla": 8.5,
        "base_rent_per_marla": 1100,
        "city_multiplier": 0.31,
        "description": "Rapidly developing residential community popular among professionals and officers."
    },
    "D.G. Khan - Blocks A to Z (City Center / College Road)": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "City Blocks D.G. Khan",
        "tier": "Mid-Tier",
        "latitude": 30.0550,
        "longitude": 70.6350,
        "base_rate_per_marla": 9.0,
        "base_rent_per_marla": 1150,
        "city_multiplier": 0.32,
        "description": "Historic planned sector blocks in downtown D.G. Khan near central commercial markets."
    },
    "D.G. Khan - Pull Daat & Jampur Road": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "Pull Daat Area",
        "tier": "Mid-Tier",
        "latitude": 30.0480,
        "longitude": 70.6320,
        "base_rate_per_marla": 8.0,
        "base_rent_per_marla": 1000,
        "city_multiplier": 0.29,
        "description": "Vibrant transit artery and residential sector connecting downtown D.G. Khan."
    },
    "D.G. Khan - Airport Road & Multan Road Link": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "Airport Road D.G. Khan",
        "tier": "Developing",
        "latitude": 30.0380,
        "longitude": 70.6250,
        "base_rate_per_marla": 6.8,
        "base_rent_per_marla": 850,
        "city_multiplier": 0.27,
        "description": "Developing avenue near D.G. Khan International Airport and bypass."
    },
    "D.G. Khan - Ghazi Ghat (Indus River Belt)": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "Ghazi Ghat Area",
        "tier": "Developing",
        "latitude": 30.0210,
        "longitude": 70.7850,
        "base_rate_per_marla": 4.5,
        "base_rent_per_marla": 550,
        "city_multiplier": 0.22,
        "description": "Historic Indus river crossing bridge area with suburban and agricultural housing."
    },
    "D.G. Khan - Cantt & Police Lines Area": {
        "city": "Dera Ghazi Khan",
        "district": "Dera Ghazi Khan",
        "society_name": "D.G. Khan Cantt",
        "tier": "Prime/Posh",
        "latitude": 30.0750,
        "longitude": 70.6480,
        "base_rate_per_marla": 12.5,
        "base_rent_per_marla": 1500,
        "city_multiplier": 0.36,
        "description": "High-security cantonment area featuring spacious official bungalows and parks."
    },

    # --- SAKHI SARWAR (D.G. KHAN DISTRICT) ---
    "Sakhi Sarwar - Main Town & Bazar Area": {
        "city": "Sakhi Sarwar",
        "district": "Dera Ghazi Khan",
        "society_name": "Main Sakhi Sarwar Town",
        "tier": "Mid-Tier",
        "latitude": 29.9892,
        "longitude": 70.3025,
        "base_rate_per_marla": 5.2,      # 5 Marla House: ~25 to 40 Lakhs
        "base_rent_per_marla": 650,      # 5 Marla Rent: ~8k to 16k PKR
        "city_multiplier": 0.21,
        "description": "Historic spiritual oasis at the foothills of Koh-e-Suleman range in South Punjab."
    },
    "Sakhi Sarwar - Darbar Road (Shrine Boulevard)": {
        "city": "Sakhi Sarwar",
        "district": "Dera Ghazi Khan",
        "society_name": "Darbar Road Sakhi Sarwar",
        "tier": "Prime/Posh",
        "latitude": 29.9910,
        "longitude": 70.3050,
        "base_rate_per_marla": 6.2,
        "base_rent_per_marla": 780,
        "city_multiplier": 0.23,
        "description": "Commercial and residential spine leading to the Sufi shrine of Hazrat Sakhi Sarwar."
    },
    "Sakhi Sarwar - Koh-e-Suleman Foothills": {
        "city": "Sakhi Sarwar",
        "district": "Dera Ghazi Khan",
        "society_name": "Hilly / Mountain Foothills",
        "tier": "Developing",
        "latitude": 29.9850,
        "longitude": 70.2980,
        "base_rate_per_marla": 3.8,
        "base_rent_per_marla": 480,
        "city_multiplier": 0.18,
        "description": "Scenic terrain along Fort Munro mountain pass."
    },

    # --- RAJANPUR DISTRICT (INDUS HIGHWAY BELT) ---
    "Rajanpur - Main City Center": {
        "city": "Rajanpur",
        "district": "Rajanpur",
        "society_name": "Rajanpur City Center",
        "tier": "Mid-Tier",
        "latitude": 29.1044,
        "longitude": 70.3301,
        "base_rate_per_marla": 6.5,      # 5 Marla House: ~30 to 52 Lakhs
        "base_rent_per_marla": 800,      # 5 Marla Rent: ~10k to 20k PKR
        "city_multiplier": 0.25,
        "description": "Headquarters of Rajanpur District along Indus Highway."
    },
    "Rajanpur - Housing Colony & Officer Block": {
        "city": "Rajanpur",
        "district": "Rajanpur",
        "society_name": "Housing Colony Rajanpur",
        "tier": "Prime/Posh",
        "latitude": 29.1120,
        "longitude": 70.3380,
        "base_rate_per_marla": 7.5,
        "base_rent_per_marla": 920,
        "city_multiplier": 0.27,
        "description": "Premier government and private residential colony in Rajanpur."
    },
    "Rajanpur - Jampur City": {
        "city": "Jampur",
        "district": "Rajanpur",
        "society_name": "Jampur City",
        "tier": "Mid-Tier",
        "latitude": 29.6433,
        "longitude": 70.5952,
        "base_rate_per_marla": 5.8,
        "base_rent_per_marla": 720,
        "city_multiplier": 0.23,
        "description": "Major commercial tehsil between D.G. Khan and Rajanpur."
    },
    "Rajanpur - Fazilpur Town": {
        "city": "Fazilpur",
        "district": "Rajanpur",
        "society_name": "Fazilpur Town",
        "tier": "Mid-Tier",
        "latitude": 29.2882,
        "longitude": 70.4439,
        "base_rate_per_marla": 4.8,
        "base_rent_per_marla": 600,
        "city_multiplier": 0.20,
        "description": "Agricultural market town on Indus Highway."
    },
    "Rajanpur - Rojhan Mazari": {
        "city": "Rojhan",
        "district": "Rajanpur",
        "society_name": "Rojhan Mazari City",
        "tier": "Developing",
        "latitude": 28.6872,
        "longitude": 69.9535,
        "base_rate_per_marla": 3.8,
        "base_rent_per_marla": 480,
        "city_multiplier": 0.18,
        "description": "Historic seat of Mazari tribe bordering Sindh and Punjab."
    },
    "Rajanpur - Kot Mithan (Mithankot)": {
        "city": "Mithankot",
        "district": "Rajanpur",
        "society_name": "Mithankot (Khwaja Ghulam Farid)",
        "tier": "Developing",
        "latitude": 28.9564,
        "longitude": 70.3725,
        "base_rate_per_marla": 4.2,
        "base_rent_per_marla": 520,
        "city_multiplier": 0.19,
        "description": "Sufi heritage town near Panjnad headworks."
    },

    # --- MUZAFFARGARH, LAYYAH, TAUNSA & KOT ADDU BELT ---
    "Muzaffargarh - City & Canal Colony": {
        "city": "Muzaffargarh",
        "district": "Muzaffargarh",
        "society_name": "Muzaffargarh City",
        "tier": "Mid-Tier",
        "latitude": 30.0703,
        "longitude": 71.1933,
        "base_rate_per_marla": 7.5,
        "base_rent_per_marla": 950,
        "city_multiplier": 0.28,
        "description": "Adjacent to Multan across Chenab River with dense transit."
    },
    "Kot Addu - City & Power Complex": {
        "city": "Kot Addu",
        "district": "Kot Addu",
        "society_name": "Kot Addu City",
        "tier": "Mid-Tier",
        "latitude": 30.4700,
        "longitude": 70.9644,
        "base_rate_per_marla": 6.0,
        "base_rent_per_marla": 780,
        "city_multiplier": 0.24,
        "description": "Industrial power hub near Taunsa Barrage on the Indus."
    },
    "Taunsa Sharif - Main City": {
        "city": "Taunsa Sharif",
        "district": "Taunsa",
        "society_name": "Taunsa Sharif Town",
        "tier": "Mid-Tier",
        "latitude": 30.7042,
        "longitude": 70.6506,
        "base_rate_per_marla": 5.5,
        "base_rent_per_marla": 700,
        "city_multiplier": 0.22,
        "description": "Historic educational and spiritual center on Indus Highway."
    },
    "Layyah - City & Housing Colony": {
        "city": "Layyah",
        "district": "Layyah",
        "society_name": "Layyah City",
        "tier": "Mid-Tier",
        "latitude": 30.9613,
        "longitude": 70.9390,
        "base_rate_per_marla": 6.5,
        "base_rent_per_marla": 820,
        "city_multiplier": 0.25,
        "description": "District capital in Thal region along eastern bank of Indus."
    },
    "Kot Sultan (Layyah District)": {
        "city": "Kot Sultan",
        "district": "Layyah",
        "society_name": "Kot Sultan Town",
        "tier": "Developing",
        "latitude": 30.7831,
        "longitude": 70.9252,
        "base_rate_per_marla": 4.5,
        "base_rent_per_marla": 580,
        "city_multiplier": 0.20,
        "description": "Tehsil town in Layyah district with growing agrarian commerce."
    },
    "Bhakkar - City & Mandi Town": {
        "city": "Bhakkar",
        "district": "Bhakkar",
        "society_name": "Bhakkar City",
        "tier": "Mid-Tier",
        "latitude": 31.6253,
        "longitude": 71.0657,
        "base_rate_per_marla": 6.0,
        "base_rent_per_marla": 750,
        "city_multiplier": 0.24,
        "description": "Important agrarian trading post in Thal desert belt."
    },
    "Lodhran - City & Railway Colony": {
        "city": "Lodhran",
        "district": "Lodhran",
        "society_name": "Lodhran City",
        "tier": "Mid-Tier",
        "latitude": 29.5339,
        "longitude": 71.6324,
        "base_rate_per_marla": 5.8,
        "base_rent_per_marla": 720,
        "city_multiplier": 0.23,
        "description": "Junction city between Bahawalpur and Multan."
    },
    "Vehari - City & People's Colony": {
        "city": "Vehari",
        "district": "Vehari",
        "society_name": "Vehari City",
        "tier": "Mid-Tier",
        "latitude": 30.0419,
        "longitude": 72.3489,
        "base_rate_per_marla": 6.8,
        "base_rent_per_marla": 850,
        "city_multiplier": 0.26,
        "description": "Major textile and cotton trading hub in South Punjab."
    },
    "Hasilpur - City Center": {
        "city": "Hasilpur",
        "district": "Bahawalpur",
        "society_name": "Hasilpur City",
        "tier": "Mid-Tier",
        "latitude": 29.6967,
        "longitude": 72.5542,
        "base_rate_per_marla": 5.0,
        "base_rent_per_marla": 650,
        "city_multiplier": 0.22,
        "description": "Flourishing agro-industrial city east of Bahawalpur."
    },
    "Ahmedpur East - City & Dera Nawab": {
        "city": "Ahmedpur East",
        "district": "Bahawalpur",
        "society_name": "Ahmedpur East",
        "tier": "Mid-Tier",
        "latitude": 29.1431,
        "longitude": 71.2598,
        "base_rate_per_marla": 5.0,
        "base_rent_per_marla": 620,
        "city_multiplier": 0.21,
        "description": "Princely state heritage town near Sadiq Garh Palace."
    },
    "Uch Sharif - Historic City": {
        "city": "Uch Sharif",
        "district": "Bahawalpur",
        "society_name": "Uch Sharif",
        "tier": "Developing",
        "latitude": 29.2384,
        "longitude": 71.0644,
        "base_rate_per_marla": 4.2,
        "base_rent_per_marla": 540,
        "city_multiplier": 0.20,
        "description": "Ancient UNESCO-candidate shrine city near Panjnad."
    },
    "Sadiqabad - City & KLP Road": {
        "city": "Sadiqabad",
        "district": "Rahim Yar Khan",
        "society_name": "Sadiqabad City",
        "tier": "Mid-Tier",
        "latitude": 28.3090,
        "longitude": 70.1307,
        "base_rate_per_marla": 7.0,
        "base_rent_per_marla": 880,
        "city_multiplier": 0.27,
        "description": "Commercial gateway city on the Punjab-Sindh boundary."
    },
    "Khanpur - City Center": {
        "city": "Khanpur",
        "district": "Rahim Yar Khan",
        "society_name": "Khanpur Katora",
        "tier": "Mid-Tier",
        "latitude": 28.6461,
        "longitude": 70.6570,
        "base_rate_per_marla": 5.8,
        "base_rent_per_marla": 720,
        "city_multiplier": 0.24,
        "description": "Agricultural tehsil center famous for sweets and commerce."
    },

    # =========================================================================
    # SOUTH PUNJAB MAJOR HUBS (MULTAN, BAHAWALPUR, RAHIM YAR KHAN, SAHIWAL)
    # =========================================================================
    "Multan - Multan Cantt (Sher Shah Road)": {
        "city": "Multan",
        "district": "Multan",
        "society_name": "Multan Cantt",
        "tier": "Prime/Posh",
        "latitude": 30.1980,
        "longitude": 71.4520,
        "base_rate_per_marla": 16.0,
        "base_rent_per_marla": 2000,
        "city_multiplier": 0.58,
        "description": "Secure, lush green cantonment zone with prime heritage bungalows and tranquility."
    },
    "Multan - DHA Multan (Bosan / Mattital Road)": {
        "city": "Multan",
        "district": "Multan",
        "society_name": "DHA Multan",
        "tier": "Developing",
        "latitude": 30.2780,
        "longitude": 71.5120,
        "base_rate_per_marla": 8.5,
        "base_rent_per_marla": 1200,
        "city_multiplier": 0.48,
        "description": "Mega-scale planned military housing scheme with international arena and golf club."
    },
    "Multan - Buch Villas": {
        "city": "Multan",
        "district": "Multan",
        "society_name": "Buch Villas Multan",
        "tier": "Prime/Posh",
        "latitude": 30.2620,
        "longitude": 71.5010,
        "base_rate_per_marla": 13.0,
        "base_rent_per_marla": 1650,
        "city_multiplier": 0.53,
        "description": "Posh gated villa enclave with underground electricity, modern malls, and parks."
    },
    "Multan - Gulgasht Colony": {
        "city": "Multan",
        "district": "Multan",
        "society_name": "Gulgasht Colony",
        "tier": "Prime/Posh",
        "latitude": 30.2250,
        "longitude": 71.4850,
        "base_rate_per_marla": 14.5,
        "base_rent_per_marla": 1850,
        "city_multiplier": 0.56,
        "description": "Vibrant upscale heart of Multan housing elite schools, eateries, and commercial plazas."
    },
    "Multan - Wapda Town": {
        "city": "Multan",
        "district": "Multan",
        "society_name": "Wapda Town Multan",
        "tier": "Mid-Tier",
        "latitude": 30.2450,
        "longitude": 71.4320,
        "base_rate_per_marla": 10.0,
        "base_rent_per_marla": 1300,
        "city_multiplier": 0.48,
        "description": "Mature, highly populated cooperative housing scheme on Northern Bypass."
    },

    # --- BAHAWALPUR ---
    "Bahawalpur - Model Town A": {
        "city": "Bahawalpur",
        "district": "Bahawalpur",
        "society_name": "Model Town A",
        "tier": "Prime/Posh",
        "latitude": 29.3880,
        "longitude": 71.6780,
        "base_rate_per_marla": 10.5,
        "base_rent_per_marla": 1400,
        "city_multiplier": 0.48,
        "description": "Historic prime residential sector of Bahawalpur with peaceful green boulevards."
    },
    "Bahawalpur - Model Town B & C": {
        "city": "Bahawalpur",
        "district": "Bahawalpur",
        "society_name": "Model Town B/C",
        "tier": "Mid-Tier",
        "latitude": 29.3810,
        "longitude": 71.6850,
        "base_rate_per_marla": 8.5,
        "base_rent_per_marla": 1150,
        "city_multiplier": 0.44,
        "description": "Established residential colony close to Victoria Hospital and Medical College."
    },
    "Bahawalpur - DHA Bahawalpur": {
        "city": "Bahawalpur",
        "district": "Bahawalpur",
        "society_name": "DHA Bahawalpur",
        "tier": "Developing",
        "latitude": 29.3320,
        "longitude": 71.6210,
        "base_rate_per_marla": 4.8,
        "base_rent_per_marla": 700,
        "city_multiplier": 0.38,
        "description": "Flagship southern defence housing scheme with wide boulevards and rapid appreciation."
    },
    "Bahawalpur - Cantt Executive Zone": {
        "city": "Bahawalpur",
        "district": "Bahawalpur",
        "society_name": "Bahawalpur Cantt",
        "tier": "Prime/Posh",
        "latitude": 29.3950,
        "longitude": 71.6620,
        "base_rate_per_marla": 11.5,
        "base_rent_per_marla": 1500,
        "city_multiplier": 0.50,
        "description": "Prestigious and secure cantonment area near historic Noor Mahal."
    },
    "Bahawalpur - Satellite Town": {
        "city": "Bahawalpur",
        "district": "Bahawalpur",
        "society_name": "Satellite Town Bahawalpur",
        "tier": "Mid-Tier",
        "latitude": 29.3650,
        "longitude": 71.7050,
        "base_rate_per_marla": 7.0,
        "base_rent_per_marla": 950,
        "city_multiplier": 0.42,
        "description": "Dense residential and commercial sector near Baghdad-ul-Jadeed railway station."
    },

    # --- RAHIM YAR KHAN ---
    "Rahim Yar Khan - Abbasia Town & Cantt": {
        "city": "Rahim Yar Khan",
        "district": "Rahim Yar Khan",
        "society_name": "Abbasia Town RYK",
        "tier": "Prime/Posh",
        "latitude": 28.4180,
        "longitude": 70.3080,
        "base_rate_per_marla": 8.5,
        "base_rent_per_marla": 1150,
        "city_multiplier": 0.44,
        "description": "Central elite residential neighborhood in Rahim Yar Khan."
    },
    "Rahim Yar Khan - Gulshan-e-Iqbal": {
        "city": "Rahim Yar Khan",
        "district": "Rahim Yar Khan",
        "society_name": "Gulshan-e-Iqbal RYK",
        "tier": "Mid-Tier",
        "latitude": 28.4250,
        "longitude": 70.3150,
        "base_rate_per_marla": 7.2,
        "base_rent_per_marla": 980,
        "city_multiplier": 0.41,
        "description": "Established residential scheme near Sheikh Zayed Medical Complex."
    },

    # =========================================================================
    # TIER 1 METROPOLITAN REGIONS (ISLAMABAD, LAHORE, KARACHI, RAWALPINDI, FAISALABAD)
    # =========================================================================
    "Islamabad - Sector F-7 (Margalla View)": {
        "city": "Islamabad",
        "district": "Islamabad",
        "society_name": "Sector F-7",
        "tier": "Prime/Posh",
        "latitude": 33.7215,
        "longitude": 73.0560,
        "base_rate_per_marla": 38.0,
        "base_rent_per_marla": 4200,
        "city_multiplier": 1.10,
        "description": "Ultra-prime CDA sector nestled at the foothills of Margalla Hills."
    },
    "Islamabad - DHA Phase 2": {
        "city": "Islamabad",
        "district": "Islamabad",
        "society_name": "DHA Phase 2 Islamabad",
        "tier": "Prime/Posh",
        "latitude": 33.5284,
        "longitude": 73.1498,
        "base_rate_per_marla": 32.0,
        "base_rent_per_marla": 3500,
        "city_multiplier": 1.05,
        "description": "Prestigious planned community along Islamabad Expressway with Giga Mall."
    },
    "Islamabad - Bahria Town Phase 7": {
        "city": "Islamabad",
        "district": "Islamabad",
        "society_name": "Bahria Town Phase 7",
        "tier": "Mid-Tier",
        "latitude": 33.5350,
        "longitude": 73.0980,
        "base_rate_per_marla": 22.0,
        "base_rent_per_marla": 2500,
        "city_multiplier": 0.92,
        "description": "Dynamic residential and commercial strip along Soan River."
    },
    "Islamabad - Sector G-11": {
        "city": "Islamabad",
        "district": "Islamabad",
        "society_name": "Sector G-11",
        "tier": "Mid-Tier",
        "latitude": 33.6690,
        "longitude": 72.9980,
        "base_rate_per_marla": 20.0,
        "base_rent_per_marla": 2400,
        "city_multiplier": 0.88,
        "description": "Established CDA middle-class residential sector near Kashmir Highway."
    },

    # --- LAHORE ---
    "Lahore - DHA Phase 5": {
        "city": "Lahore",
        "district": "Lahore",
        "society_name": "DHA Phase 5 Lahore",
        "tier": "Prime/Posh",
        "latitude": 31.4697,
        "longitude": 74.4101,
        "base_rate_per_marla": 30.0,
        "base_rent_per_marla": 3400,
        "city_multiplier": 1.05,
        "description": "The gold-standard residential enclave of Lahore with wide boulevards and LUMS adjacency."
    },
    "Lahore - Gulberg III": {
        "city": "Lahore",
        "district": "Lahore",
        "society_name": "Gulberg III",
        "tier": "Prime/Posh",
        "latitude": 31.5100,
        "longitude": 74.3450,
        "base_rate_per_marla": 32.0,
        "base_rent_per_marla": 3800,
        "city_multiplier": 1.08,
        "description": "Heart of Lahore's high-street shopping and upscale residential villas."
    },
    "Lahore - Model Town": {
        "city": "Lahore",
        "district": "Lahore",
        "society_name": "Model Town Lahore",
        "tier": "Mid-Tier",
        "latitude": 31.4850,
        "longitude": 74.3210,
        "base_rate_per_marla": 24.0,
        "base_rent_per_marla": 2800,
        "city_multiplier": 0.95,
        "description": "Iconic heritage planned cooperative society with lush central circular parks."
    },
    "Lahore - Johar Town": {
        "city": "Lahore",
        "district": "Lahore",
        "society_name": "Johar Town Lahore",
        "tier": "Mid-Tier",
        "latitude": 31.4650,
        "longitude": 74.2980,
        "base_rate_per_marla": 19.0,
        "base_rent_per_marla": 2400,
        "city_multiplier": 0.90,
        "description": "Vibrant residential and education hub surrounding Emporium Mall and Shaukat Khanum."
    },

    # --- KARACHI ---
    "Karachi - Clifton Block 5": {
        "city": "Karachi",
        "district": "Karachi",
        "society_name": "Clifton Block 5",
        "tier": "Prime/Posh",
        "latitude": 24.8180,
        "longitude": 67.0320,
        "base_rate_per_marla": 36.0,
        "base_rent_per_marla": 4200,
        "city_multiplier": 1.08,
        "description": "Coastal luxury sector featuring beachfront properties and embassies."
    },
    "Karachi - DHA Phase 6": {
        "city": "Karachi",
        "district": "Karachi",
        "society_name": "DHA Phase 6 Karachi",
        "tier": "Prime/Posh",
        "latitude": 24.7865,
        "longitude": 67.0620,
        "base_rate_per_marla": 34.0,
        "base_rent_per_marla": 4000,
        "city_multiplier": 1.05,
        "description": "Prime neighborhood housing business elite and upscale clubs."
    },
    "Karachi - Gulshan-e-Iqbal": {
        "city": "Karachi",
        "district": "Karachi",
        "society_name": "Gulshan-e-Iqbal",
        "tier": "Mid-Tier",
        "latitude": 24.9180,
        "longitude": 67.0970,
        "base_rate_per_marla": 18.0,
        "base_rent_per_marla": 2200,
        "city_multiplier": 0.88,
        "description": "Established university and cultural heart of Karachi with dense transit access."
    },

    # --- RAWALPINDI & FAISALABAD ---
    "Rawalpindi - Bahria Town Phase 4": {
        "city": "Rawalpindi",
        "district": "Rawalpindi",
        "society_name": "Bahria Town Rawalpindi",
        "tier": "Mid-Tier",
        "latitude": 33.5180,
        "longitude": 73.0850,
        "base_rate_per_marla": 18.0,
        "base_rent_per_marla": 2200,
        "city_multiplier": 0.88,
        "description": "Mature gated community with civic amenities and parks."
    },
    "Faisalabad - Kohinoor City": {
        "city": "Faisalabad",
        "district": "Faisalabad",
        "society_name": "Kohinoor City",
        "tier": "Prime/Posh",
        "latitude": 31.4120,
        "longitude": 73.1080,
        "base_rate_per_marla": 22.0,
        "base_rent_per_marla": 2600,
        "city_multiplier": 0.88,
        "description": "Faisalabad's premier luxury residential and commercial sector."
    },

    # =========================================================================
    # KPK, SINDH, BALOCHISTAN & CENTRAL PUNJAB REGIONS
    # =========================================================================
    "Peshawar - Hayatabad Phase 5": {
        "city": "Peshawar",
        "district": "Peshawar",
        "society_name": "Hayatabad Peshawar",
        "tier": "Prime/Posh",
        "latitude": 33.9850,
        "longitude": 71.4350,
        "base_rate_per_marla": 17.5,
        "base_rent_per_marla": 2100,
        "city_multiplier": 0.58,
        "description": "Premier planned township in Peshawar near Khyber Pass."
    },
    "Abbottabad - Mandian & PMA Road": {
        "city": "Abbottabad",
        "district": "Abbottabad",
        "society_name": "Mandian Abbottabad",
        "tier": "Prime/Posh",
        "latitude": 34.1688,
        "longitude": 73.2215,
        "base_rate_per_marla": 14.5,
        "base_rent_per_marla": 1800,
        "city_multiplier": 0.52,
        "description": "Scenic hill station city with pine forests and educational academies."
    },
    "Quetta - Cantt & Samungli Road": {
        "city": "Quetta",
        "district": "Quetta",
        "society_name": "Quetta Cantt",
        "tier": "Prime/Posh",
        "latitude": 30.1798,
        "longitude": 66.9750,
        "base_rate_per_marla": 12.0,
        "base_rent_per_marla": 1500,
        "city_multiplier": 0.46,
        "description": "Provincial capital of Balochistan nestled in high valley."
    },
    "Hyderabad - Qasimabad & Cantt": {
        "city": "Hyderabad",
        "district": "Hyderabad",
        "society_name": "Qasimabad Hyderabad",
        "tier": "Mid-Tier",
        "latitude": 25.3960,
        "longitude": 68.3578,
        "base_rate_per_marla": 11.0,
        "base_rent_per_marla": 1400,
        "city_multiplier": 0.45,
        "description": "Historic cultural hub along the Indus River in Sindh."
    },
    "Gujranwala - DC Colony & Cantt": {
        "city": "Gujranwala",
        "district": "Gujranwala",
        "society_name": "DC Colony Gujranwala",
        "tier": "Prime/Posh",
        "latitude": 32.1877,
        "longitude": 74.1945,
        "base_rate_per_marla": 14.0,
        "base_rent_per_marla": 1750,
        "city_multiplier": 0.55,
        "description": "Industrial manufacturing powerhouse of Upper Punjab."
    },
    "Sialkot - Cantt & Citi Housing": {
        "city": "Sialkot",
        "district": "Sialkot",
        "society_name": "Sialkot Cantt",
        "tier": "Prime/Posh",
        "latitude": 32.4945,
        "longitude": 74.5229,
        "base_rate_per_marla": 14.5,
        "base_rent_per_marla": 1800,
        "city_multiplier": 0.56,
        "description": "World-famous export hub with high diaspora investment."
    }
}

# -----------------------------------------------------------------------------
# 3. COMPREHENSIVE CITY & DISTRICT MARKET MULTIPLIER REGISTRY
# -----------------------------------------------------------------------------
# Multipliers calibrated against Islamabad/Lahore = 1.0
REGIONAL_MARKET_MULTIPLIERS = {
    # Tier-1 Metros (0.85 - 1.15)
    "islamabad": 1.05,
    "lahore": 1.00,
    "karachi": 1.02,
    "rawalpindi": 0.88,
    "faisalabad": 0.82,

    # South Punjab Major Hubs (0.42 - 0.60)
    "multan": 0.52,
    "bahawalpur": 0.46,
    "rahim yar khan": 0.42,
    "sahiwal": 0.44,
    "okara": 0.40,
    "pakpattan": 0.32,
    "burewala": 0.35,

    # D.G. Khan, Rajanpur & Koh-e-Suleman Belt (0.18 - 0.38)
    "dera ghazi khan": 0.32,
    "d.g. khan": 0.32,
    "dg khan": 0.32,
    "d.g khan": 0.32,
    "sakhi sarwar": 0.21,
    "rajanpur": 0.24,
    "jampur": 0.22,
    "fazilpur": 0.20,
    "rojhan": 0.18,
    "mithankot": 0.19,
    "fort munro": 0.22,

    # Muzaffargarh, Layyah, Taunsa & Indus Belt (0.20 - 0.30)
    "muzaffargarh": 0.28,
    "kot addu": 0.24,
    "taunsa": 0.22,
    "taunsa sharif": 0.22,
    "layyah": 0.25,
    "kot sultan": 0.20,
    "bhakkar": 0.24,
    "lodhran": 0.23,
    "vehari": 0.26,
    "hasilpur": 0.22,
    "ahmedpur east": 0.21,
    "uch sharif": 0.20,
    "sadiqabad": 0.27,
    "khanpur": 0.24,

    # KPK & Northern (0.30 - 0.58)
    "peshawar": 0.56,
    "abbottabad": 0.50,
    "mardan": 0.35,
    "swat": 0.32,
    "haripur": 0.38,
    "mansehra": 0.35,

    # Sindh & Balochistan (0.22 - 0.46)
    "hyderabad": 0.45,
    "sukkur": 0.35,
    "larkana": 0.28,
    "quetta": 0.46,
    "gwadar": 0.38,
    "khuzdar": 0.22,

    # Central & Upper Punjab (0.42 - 0.58)
    "gujranwala": 0.55,
    "sialkot": 0.55,
    "gujrat": 0.48,
    "jhelum": 0.42,
    "sargodha": 0.45,
    "sheikhupura": 0.45,
    "kasur": 0.40,
    "mianwali": 0.28
}

# -----------------------------------------------------------------------------
# 4. GEOSPATIAL DISTANCE & NEAREST DISTRICT MATCHING
# -----------------------------------------------------------------------------
def calculate_haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates great-circle distance between two GPS coordinates in kilometers."""
    R = 6371.0  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def find_nearest_registered_location(lat: float, lon: float) -> tuple:
    """
    Finds the closest pre-configured location in Pakistan based on real GPS coordinates.
    Returns (society_key, location_dict, distance_km).
    """
    best_key = None
    best_loc = None
    min_dist = float("inf")

    for key, loc in REAL_SOCIETIES_REGISTRY.items():
        dist = calculate_haversine_distance(lat, lon, loc["latitude"], loc["longitude"])
        if dist < min_dist:
            min_dist = dist
            best_key = key
            best_loc = loc

    return best_key, best_loc, min_dist

def get_city_market_multiplier(city_name: str, fallback_lat: float = None, fallback_lon: float = None) -> float:
    """
    Resolves the realistic market multiplier for any city, town, or district in Pakistan.
    If the name is not in the registry, uses geospatial proximity to the closest configured location.
    """
    clean_name = city_name.strip().lower()
    for known_city, mult in REGIONAL_MARKET_MULTIPLIERS.items():
        if known_city in clean_name or clean_name in known_city:
            return mult

    if fallback_lat is not None and fallback_lon is not None:
        _, closest_loc, _ = find_nearest_registered_location(fallback_lat, fallback_lon)
        if closest_loc:
            return closest_loc.get("city_multiplier", 0.35)

    return 0.35  # Conservative default for rural/small Pakistan towns
