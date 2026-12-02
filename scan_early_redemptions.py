"""One-time AGG premature data disappearance audit for select bonds.
This file cross-references zipped AGG observations against WRDS callable-bond data
to flag bonds that may have been redeemed early. Flagged bonds 
were reviewed against SEC filings and the FINRA fixed income site.

Confirmed early redemptions are grouped in EARLY_REDEMPTIONS, and other
reviewed bonds in NOT_REDEEMED_EARLY. Both are excluded from future scans.
New candidates are printed to the terminal with priorities 1, 2, and 3.

Terminal-return calculations remain commented out for possible future
investigations. This diagnostic scanner is not part of the backtest pipeline.
"""

from pathlib import Path
import pandas as pd

from process_investable_universe import DEFAULT_BONDS, PROJECT_ROOT

REFERENCE = PROJECT_ROOT / '01_Source_Data' / 'early_redemption_reference.csv'
START_MONTH = '2017-12'  # Set as this date to match the current backtest decision-month window.
END_MONTH = '2025-10'

'''Early redemptions: CUSIP -> (redemption date, price per $100 face).
Preserve exact FINRA/issuer redemption dates where available; otherwise
use calendar month-end given all other datasets follow this convention.
Note that redeemed bonds without a provided redemption price were defauted 
to face value rdemptions of $100 per $100 face value. '''

EARLY_REDEMPTIONS = {
    '876030AD9': ('2024-11-25', 101.0),  # Tapestry Inc; issuer/SEC-reported date; not independently checked against FINRA
    '876030AE7': ('2024-11-25', 101.0),  # Tapestry Inc; issuer/SEC-reported date; not independently checked against FINRA
    '876030AF4': ('2024-11-25', 101.0),  # Tapestry Inc; issuer/SEC-reported date; not independently checked against FINRA
    '501044DS7': ('2024-12-18', 101.0),  # Kroger Co; issuer/SEC-reported date; not independently checked against FINRA
    '501044DT5': ('2024-12-18', 101.0),  # Kroger Co; issuer/SEC-reported date; not independently checked against FINRA
    '501044DU2': ('2024-12-18', 101.0),  # Kroger Co; issuer/SEC-reported date; not independently checked against FINRA
    '76132FAC1': ('2025-02-22', 100.0),  # Retail Opportunity Investments Partnership LP; date retained from prior audit; official FINRA source not documented
    '595112BP7': ('2025-05-27', 100.0),  # Micron Technology Inc; date retained from prior audit; official FINRA source not documented
    '46590XAZ9': ('2025-07-03', 102.478),  # JBS USA / JBS USA Finance; date retained from prior audit; official FINRA source not documented
    '929160BA6': ('2024-03-01', 100.0),  # Vulcan Materials Co; issuer/SEC-reported date; not independently checked against FINRA
    '750236AX9': ('2024-03-19', 100.396),  # Radian Group Inc; issuer/SEC-reported date; not independently checked against FINRA
    '91911TAP8': ('2024-07-25', 100.0),  # Vale Overseas Ltd; issuer/SEC-reported date; not independently checked against FINRA
    '595112BV4': ('2025-10-24', 100.0),  # Micron Technology Inc; issuer/SEC-reported date; not independently checked against FINRA
    '595112CA9': ('2025-10-24', 100.0),  # Micron Technology Inc; issuer/SEC-reported date; not independently checked against FINRA
    '12673PAJ4': ('2025-10-23', 100.0),  # CA Inc; date retained from prior audit; official FINRA source not documented
    '11134LAH2': ('2025-10-23', 100.0),  # Broadcom Corp / Broadcom Cayman Finance Ltd; date retained from prior audit; official FINRA source not documented
    '928563AE5': ('2025-10-03', 100.0),  # VMware Inc; date retained from prior audit; official FINRA source not documented
    '87612BBL5': ('2025-07-15', 100.0),  # Targa Resources Partners LP; date retained from prior audit; official FINRA source not documented
    '256677AE5': ('2025-09-30', 100.0),  # Dollar General Corp; month-end modelling proxy; not a confirmed FINRA date
    '23317HAF9': ('2024-08-21', 100.0),  # DDR Corp (SITE Centers); date retained from prior audit; official FINRA source not documented
    '81618TAE0': ('2024-03-31', 100.0),  # Select Income REIT; date retained from prior audit; official FINRA source not documented
    '04273WAD3': ('2024-04-30', 100.0),  # Arrow Electronics Inc; date retained from prior audit; official FINRA source not documented
    '16412XAC9': ('2024-04-30', 100.0),  # Cheniere Energy Inc; date retained from prior audit; official FINRA source not documented
    '14162VAB2': ('2025-07-31', 100.0),  # Care Capital Properties LP; date retained from prior audit; official FINRA source not documented
    '29250NBQ7': ('2024-03-08', 100.0),  # Enbridge Inc; date retained from prior audit; official FINRA source not documented
    '462613AM2': ('2024-04-30', 100.0),  # IPALCO Enterprises Inc; date retained from prior audit; official FINRA source not documented
    '14448CBB9': ('2024-06-30', 100.0),  # Carrier Global Corp; date retained from prior audit; official FINRA source not documented
    '29364WBK3': ('2024-08-31', 100.0),  # Entergy Louisiana LLC; date retained from prior audit; official FINRA source not documented
    '581557BS3': ('2024-09-30', 100.0),  # McKesson Corp; month-end modelling proxy; not a confirmed FINRA date
    '42824CBM0': ('2024-10-31', 100.0),  # Hewlett Packard Enterprise Co; date retained from prior audit; official FINRA source not documented
    '71429MAB1': ('2024-10-02', 100.0),  # Perrigo Finance Unlimited Co; date retained from prior audit; official FINRA source not documented
    '444859BW1': ('2024-11-30', 100.0),  # Humana Inc; date retained from prior audit; official FINRA source not documented
    '559080AK2': ('2025-12-31', 100.0),  # Magellan Midstream Partners LP; month-end modelling proxy; not a confirmed FINRA date
    '844741BJ6': ('2024-12-31', 100.0),  # Southwest Airlines Co; date retained from prior audit; official FINRA source not documented
    '92556HAA5': ('2024-12-27', 100.0),  # ViacomCBS Inc (Paramount Global); date retained from prior audit; official FINRA source not documented
    '92940PAB0': ('2024-12-06', 100.0),  # WRKCo Inc (WestRock); date retained from prior audit; official FINRA source not documented
    '370334CS1': ('2025-02-28', 100.0),  # General Mills Inc; month-end modelling proxy; not a confirmed FINRA date
    '361841AJ8': ('2025-03-03', 100.0),  # GLP Capital LP / GLP Financing II Inc; date retained from prior audit; official FINRA source not documented
    '436106AA6': ('2025-02-16', 100.0),  # HollyFrontier Corp; date retained from prior audit; official FINRA source not documented
    '53522KAB9': ('2025-02-28', 100.0),  # Linde Inc; date retained from prior audit; official FINRA source not documented
    '55903VBG7': ('2025-02-28', 100.0),  # WarnerMedia Holdings Inc; date retained from prior audit; official FINRA source not documented
    '595112BM4': ('2025-02-28', 100.0),  # Micron Technology Inc; date retained from prior audit; official FINRA source not documented
    '636180BQ3': ('2025-03-06', 100.0),  # National Fuel Gas Co; date retained from prior audit; official FINRA source not documented
    '876030AB3': ('2024-11-25', 101.0),  # Tapestry Inc; issuer/SEC-reported date; not independently checked against FINRA
    '876030AC1': ('2024-11-25', 101.0),  # Tapestry Inc; issuer/SEC-reported date; not independently checked against FINRA
    '501044DR9': ('2024-12-18', 101.0),  # Kroger Co; issuer/SEC-reported date; not independently checked against FINRA
    '24703TAC0': ('2024-10-11', 100.0),  # Dell International LLC / EMC Corp; date confirmed via official FINRA site (supplied by user)
    '95001DCG3': ('2024-10-28', 100.0),  # Wells Fargo & Co; date confirmed via official FINRA site (supplied by user)
    '00206RMP4': ('2024-11-09', 100.0),  # AT&T Inc; date confirmed via official FINRA site (supplied by user)
    '31572UAG1': ('2024-11-14', 100.0),  # Fibria Overseas Finance Ltd; date confirmed via official FINRA site (supplied by user)
    '097023CT0': ('2024-12-20', 100.0),  # Boeing Co; date confirmed via official FINRA site (supplied by user)
    '025816CQ0': ('2025-02-03', 100.0),  # American Express Co; date confirmed via official FINRA site (supplied by user)
    '035240AL4': ('2025-05-30', 100),  # Anheuser-Busch InBev Worldwide Inc; date retained from prior audit; official FINRA source not documented
    '866677AK3': ('2025-05-10', 106.153),  # Sun Communities Operating LP; date retained from prior audit; official FINRA source not documented
    '866677AJ6': ('2025-05-10', 108.588),  # Sun Communities Operating LP; date retained from prior audit; official FINRA source not documented
    '74348TAU6': ('2025-06-18', 100.0),  # Prospect Capital Corp; date retained from prior audit; official FINRA source not documented
    '026874DH7': ('2025-06-26', 100.0),  # American International Group Inc; date retained from prior audit; official FINRA source not documented
    '21036PBN7': ('2025-06-12', 100.0),  # Constellation Brands Inc; date retained from prior audit; official FINRA source not documented
    '52107QAH8': ('2025-09-18', 100.0),  # Lazard Group LLC; date retained from prior audit; official FINRA source not documented
    '55336VAJ9': ('2025-04-09', 100.0),  # MPLX LP; date retained from prior audit; official FINRA source not documented
    '674599EE1': ('2025-03-31', 100.0),  # Occidental Petroleum Corp; month-end modelling proxy; not a confirmed FINRA date
    '674599EB7': ('2025-06-30', 100.0),  # Occidental Petroleum Corp; month-end modelling proxy; not a confirmed FINRA date
    '674599DC6': ('2025-06-30', 100.0),  # Occidental Petroleum Corp; month-end modelling proxy; not a confirmed FINRA date
    '92343VDD3': ('2025-04-23', 100.0),  # Verizon Communications Inc; date retained from prior audit; official FINRA source not documented
    '559222AX2': ('2025-05-23', 100.0),  # Magna International Inc; date retained from prior audit; official FINRA source not documented
    '65163LAQ2': ('2025-02-07', 100.0),  # Newmont Corp / Newcrest Finance Pty Ltd; date retained from prior audit; official FINRA source not documented
    '125523CR9': ('2025-03-31', 100.0),  # The Cigna Group; month-end modelling proxy; not a confirmed FINRA date
    '302491AW5': ('2025-06-30', 100.0),  # FMC Corp; month-end modelling proxy; not a confirmed FINRA date
    '651229AW6': ('2025-05-31', 100.0),  # Newell Rubbermaid Inc; date retained from prior audit; official FINRA source not documented
    '00751YAH9': ('2025-10-31', 100.0),  # Advance Auto Parts Inc; month-end modelling proxy; not a confirmed FINRA date
    '031162DN7': ('2025-12-31', 100.0),  # Amgen Inc; month-end modelling proxy; not a confirmed FINRA date
    '95000U2K8': ('2025-02-11', 100.0),  # Wells Fargo & Co; date confirmed via official FINRA site (supplied by user)
    '198280AF6': ('2025-03-24', 100.0),  # Columbia Pipeline Group Inc; date confirmed via official FINRA site (supplied by user)
    '26885BAC4': ('2025-05-01', 100.0),  # EQM Midstream Partners LP; date confirmed via official FINRA site (supplied by user)
    '025816CY3': ('2025-07-01', 100.0),  # American Express Co; date confirmed via official FINRA site (supplied by user)
    '81180WAR2': ('2025-06-11', 100.0),  # Seagate HDD Cayman; date confirmed via official FINRA site (supplied by user)
    '37045VAV2': ('2025-09-01', 100.0),  # General Motors Corp; date confirmed via official FINRA site (supplied by user)
    '403949AB6': ('2025-08-30', 100.0),  # HF Sinclair Corp; date confirmed via official FINRA site (supplied by user)
    '403949AP5': ('2025-08-31', 100.0),  # HF Sinclair Corp; month-end modelling proxy; not a confirmed FINRA date
    '44106MAV4': ('2025-09-04', 100.0),  # Hospitality Properties Trust (Service Properties Trust); date confirmed via official FINRA site (supplied by user)
    '87264AAT2': ('2025-09-01', 100.0),  # T-Mobile USA Inc; date confirmed via official FINRA site (supplied by user)
    '98978VAU7': ('2025-08-28', 100.0),  # Zoetis Inc; date confirmed via official FINRA site (supplied by user)
    '023135BN5': ('2025-09-05', 100.0),  # Amazon.com Inc; date confirmed via official FINRA site (supplied by user)
    '28622HAA9': ('2025-09-19', 100.0),  # Elevance Health Inc; date confirmed via official FINRA site (supplied by user)
    '361841AH2': ('2025-09-12', 100.0),  # GLP Capital LP / GLP Financing II Inc; date confirmed via official FINRA site (supplied by user)
    '674599CH6': ('2025-09-30', 100.0),  # Occidental Petroleum Corp; date confirmed via official FINRA site (supplied by user)
    '931427AQ1': ('2025-09-30', 100.0),  # Walgreens Boots Alliance Inc; month-end modelling proxy; not a confirmed FINRA date
    '966837AE6': ('2025-09-30', 100.0),  # Whole Foods Market Inc; month-end modelling proxy; not a confirmed FINRA date
    '85207UAK1': ('2025-10-31', 100.0),  # Sprint Corp; month-end modelling proxy; not a confirmed FINRA date
    '302491AS4': ('2023-12-21', 100.0),  # FMC Corp; issuer/SEC-reported date; not independently checked against FINRA
    '44106MAS1': ('2023-12-09', 100.0),  # Hospitality Properties Trust (Service Properties Trust); issuer/SEC-reported date; not independently checked against FINRA
    '81721MAK5': ('2024-01-31', 100.0),  # Diversified Healthcare Trust; month-end modelling proxy; not a confirmed FINRA date
    '559080AH9': ('2024-02-29', 100.0),  # Magellan Midstream Partners LP; month-end modelling proxy; not a confirmed FINRA date
    '013817AW1': ('2024-07-01', 100.0),  # Howmet Aerospace Inc; issuer/SEC-reported date; not independently checked against FINRA
    '105340AN3': ('2024-06-07', 100.0),  # Brandywine Operating Partnership LP; issuer/SEC-reported date; not independently checked against FINRA
    '887389AJ3': ('2024-06-24', 100.0),  # Timken Co; issuer/SEC-reported date; not independently checked against FINRA
    '896522AH2': ('2024-06-25', 100.0),  # Trinity Industries Inc; issuer/SEC-reported date; not independently checked against FINRA
    '01959EAC2': ('2024-07-24', 100.0),  # Allied World Assurance Holdings; issuer/SEC-reported date; not independently checked against FINRA
    '202795JE1': ('2024-07-31', 100.0),  # Commonwealth Edison Co; month-end modelling proxy; not a confirmed FINRA date
    '23317HAD4': ('2024-08-23', 100.0),  # SITE Centers Corp; issuer/SEC-reported date; not independently checked against FINRA
    '23317HAE2': ('2024-08-23', 99.4),  # SITE Centers Corp; issuer/SEC-reported date; not independently checked against FINRA
    '256677AD7': ('2025-04-29', 100),  # Dollar General Corp; date confirmed via official FINRA site (supplied by user)
    '174610AJ4': ('2025-07-03', 100),  # Citizens Financial Group Inc; issuer/SEC-reported date; not independently checked against FINRA
    '21036PAP3': ('2025-07-02', 100),  # Constellation Brands Inc; issuer/SEC-reported date; not independently checked against FINRA
    '88947EAR1': ('2025-07-15', 100),  # Toll Brothers Finance Corp; date confirmed via official FINRA site (supplied by user)
    '06652KAA1': ('2025-08-22', 100),  # BankUnited Inc; issuer/SEC-reported date; not independently checked against FINRA
    '25179MAV5': ('2025-09-15', 100),  # Devon Energy Corp; date confirmed via official FINRA site (supplied by user)
    '86765BAS8': ('2025-09-22', 100),  # Sunoco Logistics Partners Operations LP (Energy Transfer); date confirmed via official FINRA site (supplied by user)
    '843646AM2': ('2025-10-21', 100),  # Southern Power Co; date confirmed via official FINRA site (supplied by user)
    '681936BH2': ('2025-10-15', 100),  # Omega Healthcare Investors Inc; date confirmed via official FINRA site (supplied by user)
    '174610AK1': ('2025-11-03', 100),  # Citizens Financial Group Inc; issuer/SEC-reported date; not independently checked against FINRA
    '92345YAD8': ('2025-04-21', 100),  # Verisk Analytics Inc; date confirmed via official FINRA site (supplied by user)
    '12505BAD2': ('2025-05-28', 100.17),  # CBRE Services Inc; date confirmed via official FINRA site (supplied by user)
    '053015AE3': ('2025-06-15', 100),  # Automatic Data Processing Inc; date confirmed via official FINRA site (supplied by user)
    '09062XAF0': ('2025-06-27', 100),  # Biogen Inc; date confirmed via official FINRA site (supplied by user)
    '20030NBN0': ('2025-06-05', 100),  # Comcast Corp; date confirmed via official FINRA site (supplied by user)
    '29250RAW6': ('2025-07-28', 100),  # Enbridge Energy Partners LP; date confirmed via official FINRA site (supplied by user)
    '931427AB4': ('2025-09-29', 100),  # Walgreens Boots Alliance Inc; date confirmed via official FINRA site (supplied by user)
    '931427AC2': ('2025-09-29', 100),  # Walgreens Boots Alliance Inc; redemption date not independently confirmed on official FINRA site
    '98978VAK9': ('2025-09-17', 100),  # Zoetis Inc; date confirmed via official FINRA site (supplied by user)
    '58013MEY6': ('2025-11-03', 100),  # McDonald's Corp; date confirmed via official FINRA site (supplied by user)
    '279158AL3': ('2024-11-21', 100.763),  # Ecopetrol SA; issuer/SEC-reported date; not independently checked against FINRA
    '47102XAJ4': ('2024-11-07', 100),  # Janus Henderson US Holdings Inc; issuer/SEC-reported date; not independently checked against FINRA
    '85207UAJ4': ('2024-11-15', 100),  # Sprint Corp; issuer/SEC-reported date; not independently checked against FINRA
    '674599CG8': ('2024-12-30', 100),  # Occidental Petroleum Corp; date confirmed via official FINRA site (supplied by user)
    '68268NAP8': ('2024-12-15', 100),  # ONEOK Partners LP; date confirmed via official FINRA site (supplied by user)
    '898813AP5': ('2024-12-16', 100),  # Tucson Electric Power Co; date confirmed via official FINRA site (supplied by user)
    '025816BK4': ('2024-11-04', 100),  # American Express Co; date confirmed via official FINRA site (supplied by user)
    '00037BAE2': ('2020-12-31', 100),  # ABB Finance USA Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '035242AL0': ('2020-12-31', 100),  # Anheuser-Busch InBev Finance Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '05531FAZ6': ('2020-12-31', 100),  # BB&T Corp; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '78355HKC2': ('2020-12-31', 100),  # Ryder System Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '026874DG9': ('2021-02-28', 100),  # American International Group Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '151020BA1': ('2021-03-31', 100.15),  # Celgene Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '460146CP6': ('2021-10-31', 100),  # International Paper Co; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '31620MAT3': ('2021-04-30', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '58507LAC3': ('2022-05-31', 100.15),  # Medtronic Global Holdings SCA; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '035240AJ9': ('2020-12-31', 100),  # Anheuser-Busch InBev Worldwide Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '44106MAU6': ('2020-12-31', 100),  # Hospitality Properties Trust; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '7591EPAM2': ('2020-12-31', 100),  # Regions Financial Corp; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '88579YAU5': ('2020-12-31', 100),  # 3M Co; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '88579YBA8': ('2020-12-31', 100),  # 3M Co; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '285512AC3': ('2021-02-28', 100),  # Electronic Arts Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '37045XBF2': ('2021-02-28', 100),  # General Motors Financial Co Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '82481LAB5': ('2021-01-31', 100),  # Shire Acquisitions Investments Ireland DAC; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '828807CX3': ('2021-01-31', 100),  # Simon Property Group LP; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '88160QAN3': ('2021-01-31', 100),  # Tesoro Logistics LP / Tesoro Logistics Finance Corp; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '883556BN1': ('2021-01-31', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '12673PAH8': ('2021-02-28', 100),  # CA Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '25389JAS5': ('2021-02-28', 104.71),  # Digital Realty Trust LP; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '373334KF7': ('2021-03-31', 100),  # Georgia Power Co; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '651229AU0': ('2021-03-31', 100),  # Newell Rubbermaid Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '724479AK6': ('2021-02-28', 100),  # Pitney Bowes Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '891906AD1': ('2021-03-31', 100),  # Total System Services Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '015271AM1': ('2021-03-31', 100),  # Alexandria Real Estate Equities Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '124857AS2': ('2021-03-31', 100),  # CBS Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '26138EAV1': ('2021-03-31', 100),  # Dr Pepper Snapple Group Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '29736RAH3': ('2021-04-30', 100),  # Estée Lauder Companies Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '574599BL9': ('2021-03-31', 100),  # Masco Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '666807BQ4': ('2021-03-31', 100),  # Northrop Grumman Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '87854XAD3': ('2021-03-31', 100),  # TechnipFMC PLC; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '92277GAK3': ('2021-03-31', 104.88),  # Ventas Realty LP; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '959802AU3': ('2021-04-30', 100),  # Western Union Co; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '053807AT0': ('2021-05-31', 101.67),  # Avnet Inc; user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '06406FAB9': ('2021-04-30', 100),  # Bank of New York Mellon Corp; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '0258M0EB1': ('2021-04-30', 100),  # American Express Credit Corp; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '88579YBF7': ('2021-03-31', 100),  # 3M Co; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '437076BL5': ('2021-03-31', 100.15),  # Home Depot Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '15189XAP3': ('2021-05-31', 100),  # CenterPoint Energy Houston Electric LLC; user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '38141GWC4': ('2021-04-30', 100),  # Goldman Sachs Group Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '05531FBD4': ('2021-08-31', 100),  # BB&T Corp; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '21036PAR9': ('2021-08-31', 100),  # Constellation Brands Inc; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '21036PAW8': ('2021-08-31', 100),  # Constellation Brands Inc; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '478375AF5': ('2021-09-30', 100),  # Johnson Controls International PLC; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '7591EPAP5': ('2021-08-31', 100),  # Regions Financial Corp; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '294429AK1': ('2021-05-31', 100),  # Equifax Inc; user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '842587CS4': ('2021-06-30', 100),  # Southern Co; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '037833CC2': ('2021-07-31', 100),  # Apple Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '14042RBT7': ('2021-08-31', 100),  # Capital One NA; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '50077LAS5': ('2021-05-31', 100),  # Kraft Heinz Foods Co; user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '50077LAK2': ('2021-07-31', 100),  # Kraft Heinz Foods Co; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '233331BA4': ('2023-07-31', 100),  # DTE Energy Co; user-confirmed redemption, 2023-07 month-end proxy (exact day not supplied); dataset last observed 2021-06, earlier exit remains unexplained
    '233331AV9': ('2022-04-30', 100),  # DTE Energy Co; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied); dataset last observed 2021-06, earlier exit remains unexplained
    '075887BT5': ('2021-09-30', 100),  # Becton Dickinson & Co; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '724479AL4': ('2021-09-30', 100),  # Pitney Bowes Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '05565QDP0': ('2021-07-31', 100.125),  # BP Capital Markets PLC; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '10373QBA7': ('2021-07-31', 100.125),  # BP Capital Markets America Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '774341AH4': ('2021-08-31', 100),  # Rockwell Collins Inc; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '03523TBX5': ('2021-06-30', 100),  # Anheuser-Busch InBev Worldwide Inc; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '95040QAE4': ('2021-04-30', 100),  # Welltower Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '31428XBM7': ('2021-05-31', 100.15),  # FedEx Corp; user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '20030NBX8': ('2021-06-30', 100),  # Comcast Corp; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '29444UAR7': ('2021-06-30', 107.256),  # Equinix Inc; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '44701QBD3': ('2021-06-30', 100),  # Huntsman International LLC; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '26441CAR6': ('2021-08-31', 100),  # Duke Energy Corp; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '26969PAA6': ('2021-07-31', 100),  # Eagle Materials Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '14149YBF4': ('2021-09-30', 100),  # Cardinal Health Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '278865AU4': ('2021-09-30', 100),  # Ecolab Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '278865AY6': ('2021-09-30', 100),  # Ecolab Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '80007RAB1': ('2021-09-30', 100),  # Sands China Ltd; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '824348BB1': ('2021-10-31', 100),  # Sherwin-Williams Co; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '032654AL9': ('2021-10-31', 100),  # Analog Devices Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '032654AM7': ('2021-10-31', 100.1),  # Analog Devices Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '42824CBF5': ('2021-10-31', 100),  # Hewlett Packard Enterprise Co; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '69362BBC5': ('2021-10-31', 100),  # PSEG Power LLC; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '03349MAC9': ('2021-12-31', 100),  # Andeavor; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '256746AF5': ('2021-12-31', 104.38),  # Dollar Tree Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '75513EBW0': ('2021-08-31', 100),  # Raytheon Technologies Corp; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '78355HKB4': ('2021-08-31', 100),  # Ryder System Inc; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '828807DA2': ('2021-08-31', 100),  # Simon Property Group LP; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '828807DB0': ('2021-08-31', 100),  # Simon Property Group LP; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '23355LAC0': ('2021-09-30', 100),  # DXC Technology Co; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '23355LAD8': ('2021-09-30', 100.35),  # DXC Technology Co; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '78572XAF8': ('2021-10-31', 100),  # Sabra Health Care LP / Sabra Capital Corp; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '878237AG1': ('2021-10-31', 100),  # Tech Data Corp; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '878237AH9': ('2021-10-31', 100),  # Tech Data Corp; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '06051GFZ7': ('2021-10-31', 100),  # Bank of America Corp; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '56585ABA9': ('2021-12-31', 100),  # Marathon Petroleum Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '595112BL6': ('2021-11-30', 100),  # Micron Technology Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '883556CG5': ('2021-12-31', 100.50),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '00772BAR2': ('2021-12-31', 100),  # AerCap Ireland Capital Ltd / AerCap Global Aviation Trust; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '06738EAS4': ('2022-01-31', 100),  # Barclays PLC; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '17401QAS0': ('2022-01-31', 100),  # Citizens Bank NA; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '883556BR2': ('2021-12-31', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '883556BX9': ('2021-12-31', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '80281LAF2': ('2022-01-31', 100),  # Santander UK Group Holdings PLC; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '559079AK4': ('2022-01-31', 100),  # Magellan Health Inc; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '22160KAK1': ('2021-12-31', 100),  # Costco Wholesale Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '78355HKD0': ('2022-02-28', 100),  # Ryder System Inc; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '928563AB1': ('2022-01-31', 100),  # VMware Inc; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '949746SK8': ('2022-01-31', 100),  # Wells Fargo & Co; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '03350WAA7': ('2022-08-31', 100),  # Andeavor Logistics LP / Tesoro Logistics Finance Corp; user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '00774MAA3': ('2022-03-31', 100),  # AerCap Ireland Capital DAC / AerCap Global Aviation Trust; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '035242AP1': ('2022-02-28', 107.054),  # Anheuser-Busch InBev Finance Inc; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '651639AT3': ('2022-01-31', 100),  # Newmont Goldcorp Corp; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '05723KAD2': ('2022-01-31', 100),  # Baker Hughes Co; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '0258M0EG0': ('2022-01-31', 100),  # American Express Credit Corp; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '00287YCS6': ('2022-01-31', 100),  # AbbVie Inc; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '375558BH5': ('2022-02-28', 100),  # Gilead Sciences Inc; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '674599CK9': ('2022-01-31', 100),  # Occidental Petroleum Corp; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '25746UCR8': ('2021-12-31', 100.15),  # Dominion Energy Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '67078AAC7': ('2021-12-31', 100),  # nVent Finance Sarl; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '929089AD2': ('2021-11-30', 100),  # Voya Financial Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '031162CP3': ('2021-12-31', 100),  # Amgen Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '05565QDG0': ('2021-12-31', 100.20),  # BP Capital Markets PLC; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '05565QDL9': ('2021-12-31', 100),  # BP Capital Markets PLC; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '10373QAW0': ('2021-12-31', 100),  # BP Capital Markets America Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '10373QAY6': ('2021-12-31', 100),  # BP Capital Markets America Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '126650CV0': ('2021-12-31', 100),  # CVS Health Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '15189TAR8': ('2021-12-31', 100.125),  # CenterPoint Energy Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '15189WAK6': ('2021-12-31', 100),  # CenterPoint Energy Resources Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '65339KAW0': ('2021-12-31', 100),  # NextEra Energy Capital Holdings Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '65339KBG4': ('2021-12-31', 100),  # NextEra Energy Capital Holdings Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '65339KBH2': ('2021-12-31', 100),  # NextEra Energy Capital Holdings Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '65339KBQ2': ('2021-12-31', 100),  # NextEra Energy Capital Holdings Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '816851BF5': ('2021-12-31', 100),  # Sempra Energy; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '871829BG1': ('2021-12-31', 100),  # Sysco Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '19828JAB4': ('2022-01-31', 100),  # Columbia Property Trust Operating Partnership; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '25389JAQ9': ('2022-02-28', 100),  # Digital Realty Trust LP; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '48128BAB7': ('2022-01-31', 100),  # JPMorgan Chase & Co; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '81180WAV3': ('2022-02-28', 100),  # Seagate HDD Cayman; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '44644AAH0': ('2022-03-31', 100),  # Huntington National Bank; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '120568BA7': ('2022-03-31', 100),  # Bunge Ltd Finance Corp; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '56585ABG6': ('2021-12-31', 100),  # Marathon Petroleum Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '15189TAU1': ('2022-03-31', 100),  # CenterPoint Energy Inc; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '377373AJ4': ('2022-05-31', 100),  # GlaxoSmithKline Capital PLC; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '025932AK0': ('2022-06-30', 100),  # American Financial Group Inc; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '615369AK1': ('2022-09-30', 100),  # Moody's Corp; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '177376AG5': ('2022-09-30', 100),  # Citrix Systems Inc; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '57772KAD3': ('2023-04-30', 100),  # Maxim Integrated Products Inc; user-confirmed redemption, 2023-04 month-end proxy (exact day not supplied)
    '25470DAQ2': ('2022-12-31', 100),  # Discovery Communications LLC; user-confirmed redemption, 2022-12 month-end proxy (exact day not supplied)
    '26884LAE9': ('2022-03-31', 100),  # EQT Corp; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '166764BK5': ('2022-05-31', 100),  # Chevron Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '11135FAZ4': ('2022-04-30', 100),  # Broadcom Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '11135FBC4': ('2022-04-30', 100),  # Broadcom Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '05565QDF2': ('2022-06-30', 100),  # BP Capital Markets PLC; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '14042RHC8': ('2022-07-31', 100),  # Capital One NA; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '21036PAX6': ('2023-01-31', 100),  # Constellation Brands Inc; user-confirmed redemption, 2023-01 month-end proxy (exact day not supplied)
    '458140BB5': ('2022-04-30', 100),  # Intel Corp; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '07177MAL7': ('2022-04-30', 100),  # Baxalta Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '025816BM0': ('2022-07-31', 100),  # American Express Co; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '345397YQ0': ('2022-07-31', 100),  # Ford Motor Credit Co LLC; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '44644AAB3': ('2022-07-31', 100),  # Huntington National Bank; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '55336VAQ3': ('2022-09-30', 100),  # MPLX LP; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '42824CAN9': ('2022-08-31', 100),  # Hewlett Packard Enterprise Co; user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '24703TAA4': ('2023-04-30', 100),  # Dell International LLC / EMC Corp; user-confirmed redemption, 2023-04 month-end proxy (exact day not supplied)
    '025816BW8': ('2023-07-31', 100),  # American Express Co; user-confirmed redemption, 2023-07 month-end proxy (exact day not supplied)
    '25278XAL3': ('2022-03-31', 100),  # Diamondback Energy Inc; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '370334CE2': ('2022-05-31', 100),  # General Mills Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00108WAD2': ('2022-07-31', 100),  # American Electric Power Co Inc; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '45866FAG9': ('2022-06-30', 100),  # Intercontinental Exchange Inc; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '26078JAB6': ('2022-11-30', 100),  # DuPont de Nemours Inc; user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '00774MAF2': ('2023-02-28', 100),  # AerCap Ireland Capital DAC / AerCap Global Aviation Trust; user-confirmed redemption, 2023-02 month-end proxy (exact day not supplied)
    '55336VAE0': ('2023-04-30', 100),  # MPLX LP; user-confirmed redemption, 2023-04 month-end proxy (exact day not supplied)
    '024836AD0': ('2022-08-31', 100),  # American Campus Communities Operating Partnership LP; user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '024836AE8': ('2022-08-31', 100),  # American Campus Communities Operating Partnership LP; user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '00206RHR6': ('2022-04-30', 100),  # AT&T Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '00206RHS4': ('2022-04-30', 100),  # AT&T Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '00206RCT7': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00206RDC3': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00206RDD1': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00206RDP4': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '20826FAQ9': ('2022-05-31', 100),  # ConocoPhillips Co; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00287YCT4': ('2022-07-31', 100),  # AbbVie Inc; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '05565QDB1': ('2022-06-30', 100),  # BP Capital Markets PLC; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '10373QAD2': ('2022-08-31', 100),  # BP Capital Markets America Inc; user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '171340AK8': ('2022-07-31', 100),  # Church & Dwight Co Inc; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '45866FAE4': ('2022-06-30', 100),  # Intercontinental Exchange Inc; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '126650CQ1': ('2022-09-30', 100),  # CVS Health Corp; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '465685AM7': ('2022-09-30', 100),  # ITC Holdings Corp; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '62957HAC9': ('2022-11-30', 100),  # Nabors Industries Inc; user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '651229AV8': ('2022-10-31', 100.002),  # Newell Rubbermaid Inc; user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '571748BA9': ('2022-11-30', 100),  # Marsh & McLennan Cos Inc; user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '85205TAJ9': ('2022-11-30', 100),  # Sprint Corp; user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '16412XAD7': ('2023-01-31', 100),  # Cheniere Energy Inc; user-confirmed redemption, 2023-01 month-end proxy (exact day not supplied)
    '81180WAT8': ('2023-06-30', 100),  # Seagate HDD Cayman; user-confirmed redemption, 2023-06 month-end proxy (exact day not supplied)
    '526057CR3': ('2023-08-31', 100),  # Lennar Corp; user-confirmed redemption, 2023-08 month-end proxy (exact day not supplied)
    '11120VAB9': ('2020-12-31', 105.133),  # Brixmor Operating Partnership LP; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '502413BA4': ('2020-12-31', 100),  # L3Harris Technologies Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '90265EAJ9': ('2020-12-31', 100),  # UDR Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '756109AN4': ('2021-01-31', 100),  # Realty Income Corp; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '40414LAJ8': ('2021-02-28', 100),  # Healthpeak Properties Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '40414LAK5': ('2021-02-28', 100),  # Healthpeak Properties Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '40414LAL3': ('2021-02-28', 100),  # Healthpeak Properties Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '26884LAP4': ('2023-06-30', 100),  # EQT Corp; user-confirmed redemption, 2023-06 month-end proxy (exact day not supplied)
    '269246BQ6': ('2023-07-31', 100),  # E*TRADE Financial Corp; user-confirmed redemption, 2023-07 month-end proxy (exact day not supplied)
    '269246BS2': ('2023-07-31', 100),  # E*TRADE Financial Corp; user-confirmed redemption, 2023-07 month-end proxy (exact day not supplied)
    '23317HAG7': ('2023-11-30', 100),  # DDR Corp (SITE Centers); user-confirmed redemption, 2023-11 month-end proxy (exact day not supplied)
    '031162BM1': ('2020-12-31', 100),  # Amgen Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '086516AL5': ('2020-12-31', 100),  # Best Buy Co Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '12505BAC4': ('2020-12-31', 100),  # CBRE Services Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '125896BK5': ('2020-12-31', 100),  # CMS Energy Corporation; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '126408GZ0': ('2020-12-31', 100),  # CSX Corp; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '375558AQ6': ('2021-01-31', 100),  # Gilead Sciences Inc; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '437076AW2': ('2021-01-31', 100),  # Home Depot Inc; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '44107TAT3': ('2020-12-31', 100),  # Host Hotels & Resorts LP; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '460146CJ0': ('2020-12-31', 100),  # International Paper Co; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '494550BT2': ('2021-01-31', 100),  # Kinder Morgan Energy Partners LP; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '674599BY0': ('2020-12-31', 100),  # Occidental Petroleum Corp; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '760759AP5': ('2020-12-31', 100),  # Republic Services Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '88732JAX6': ('2020-12-31', 100),  # Time Warner Cable LLC; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '48203RAJ3': ('2021-01-31', 100),  # user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '882508AY0': ('2021-02-28', 100),  # Texas Instruments Inc; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '883556BF8': ('2021-01-31', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2021-01 month-end proxy (exact day not supplied)
    '00912XAM6': ('2021-03-31', 100),  # Air Lease Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '10112RAS3': ('2021-02-28', 100),  # Boston Properties LP; user-confirmed redemption, 2021-02 month-end proxy (exact day not supplied)
    '12189LAD3': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '126408GV9': ('2021-03-31', 100),  # CSX Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '65339KAA8': ('2021-03-31', 100),  # NextEra Energy Capital Holdings Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '86765BAR0': ('2021-03-31', 100),  # Sunoco Logistics Partners Operations LP (Energy Transfer); user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '958254AA2': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '00846UAH4': ('2021-04-30', 100),  # Agilent Technologies Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '124857AG8': ('2021-03-31', 100),  # CBS Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '149123BX8': ('2021-03-31', 100),  # Caterpillar Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '87233QAA6': ('2021-03-31', 100),  # TC PipeLines LP; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '90265EAK6': ('2021-03-31', 100),  # UDR Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '637071AJ0': ('2021-04-30', 103.72),  # NOV Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '42217KBA3': ('2021-04-30', 100),  # Welltower Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '565849AK2': ('2021-04-30', 100),  # Marathon Oil Corp; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '31620MAK2': ('2021-04-30', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '31620MAM8': ('2021-04-30', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '31620MAR7': ('2021-04-30', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '26138EAP4': ('2021-03-31', 100),  # Dr Pepper Snapple Group Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '29273RAN9': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '30249UAB7': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '391164AE0': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '418056AT4': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '431282AN2': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '489170AC4': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '574599BJ4': ('2021-03-31', 100),  # Masco Corp; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '626717AF9': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '636180BK6': ('2021-03-31', 100),  # National Fuel Gas Co; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '637417AF3': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '74340XBE0': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '84756NAB5': ('2021-03-31', 100),  # user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '92553PAM4': ('2021-03-31', 100),  # Viacom Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '92553PAT9': ('2021-03-31', 100),  # Viacom Inc; user-confirmed redemption, 2021-03 month-end proxy (exact day not supplied)
    '001192AJ2': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '125509BS7': ('2021-04-30', 100),  # Cigna Holding Company; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '212015AH4': ('2021-04-30', 100),  # Continental Resources Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '219350BB0': ('2021-05-31', 100),  # user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '22003BAG1': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '22003BAH9': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '250847EG1': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '257559AH7': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '343498AA9': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '380956AF9': ('2021-04-30', 100),  # user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '571748AR3': ('2021-04-30', 100),  # Marsh & McLennan Cos Inc; user-confirmed redemption, 2021-04 month-end proxy (exact day not supplied)
    '84345PAB8': ('2021-05-31', 100),  # user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '260543CJ0': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '26441YAW7': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '496902AJ6': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '55448QAS5': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '92343VBJ2': ('2021-05-31', 100),  # Verizon Communications Inc; user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '94973VAW7': ('2021-05-31', 100),  # user-confirmed redemption, 2021-05 month-end proxy (exact day not supplied)
    '12189LAF8': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '25466AAF8': ('2021-07-31', 100),  # Discover Bank; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '233331AS6': ('2021-07-31', 100),  # DTE Energy Co; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '233331AR8': ('2021-08-31', 100),  # DTE Energy Co; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '249030AC1': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '26441CAF2': ('2021-06-30', 100),  # Duke Energy Corp; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '28370TAE9': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '29250RAU0': ('2021-06-30', 100),  # Enbridge Energy Partners LP; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '29717PAL1': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '452308AP4': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '50188FAE5': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '50540RAL6': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '55448QAQ9': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '67103HAB3': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '69352PAD5': ('2021-07-31', 100),  # PPL Capital Funding Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '69352PAE3': ('2021-07-31', 104.194),  # PPL Capital Funding Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '69352PAF0': ('2021-07-31', 100),  # PPL Capital Funding Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '69362BAY8': ('2021-06-30', 100),  # PSEG Power LLC; user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '87165BAC7': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '883203BS9': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '88732JBA5': ('2021-07-31', 100),  # Time Warner Cable LLC; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '976656CD8': ('2021-06-30', 100),  # user-confirmed redemption, 2021-06 month-end proxy (exact day not supplied)
    '081437AH8': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '219350AZ8': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '457153AF1': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '457153AG9': ('2021-08-31', 101),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '655664AP5': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '69351UAP8': ('2021-07-31', 100),  # user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '69352PAK9': ('2021-07-31', 100),  # PPL Capital Funding Inc; user-confirmed redemption, 2021-07 month-end proxy (exact day not supplied)
    '835495AK8': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '92276MAZ8': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '059165ED8': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '136385AR2': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '292505AJ3': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '375558AU7': ('2021-09-30', 100),  # Gilead Sciences Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '406216AZ4': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '565849AL0': ('2021-09-30', 110),  # Marathon Oil Corp; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '571903AM5': ('2021-09-30', 100),  # user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '61945CAA1': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '655844BG2': ('2021-09-30', 100),  # user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '755111BX8': ('2021-08-31', 100),  # Raytheon Technologies Corp; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '898813AK6': ('2021-08-31', 100),  # Tucson Electric Power Co; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '828807CN5': ('2021-09-30', 100),  # Simon Property Group LP; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '023135AM8': ('2021-10-31', 100),  # Amazon.com Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '939653AM3': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '96950FAH7': ('2021-08-31', 100),  # user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '98462YAB6': ('2021-09-30', 100),  # Xerox Corp; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '98956PAC6': ('2021-08-31', 100),  # Zimmer Biomet Holdings Inc; user-confirmed redemption, 2021-08 month-end proxy (exact day not supplied)
    '05348EAQ2': ('2021-09-30', 100),  # AvalonBay Communities Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '136375BV3': ('2021-09-30', 100),  # Canadian National Railway Co; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '26884AAZ6': ('2021-09-30', 100),  # Equity Residential; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '690742AD3': ('2021-09-30', 100),  # user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '695156AQ2': ('2021-10-31', 100),  # user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '81618TAD2': ('2021-09-30', 100),  # Select Income REIT; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '867224AA5': ('2021-09-30', 100),  # Suncor Energy Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '875484AG2': ('2021-09-30', 100),  # user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '920355AG9': ('2021-10-31', 100),  # Valspar Corp; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '931427AF5': ('2021-09-30', 100),  # Walgreens Boots Alliance Inc; user-confirmed redemption, 2021-09 month-end proxy (exact day not supplied)
    '008916AL2': ('2021-12-31', 103.99),  # Agrium Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '032095AB7': ('2021-11-30', 100),  # Amphenol Corp; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '032654AH8': ('2021-10-31', 100),  # Analog Devices Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '032654AJ4': ('2021-10-31', 100),  # Analog Devices Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '10112RAU8': ('2021-10-31', 100),  # Boston Properties LP; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '151191AW3': ('2021-10-31', 100),  # Celulosa Arauco y Constitucion SA; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '15135UAG4': ('2021-10-31', 100),  # Cenovus Energy Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '34354PAD7': ('2021-10-31', 100),  # user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '370334BM5': ('2021-10-31', 100),  # General Mills Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '448055AJ2': ('2021-10-31', 100),  # Husky Energy Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '55616XAF4': ('2021-10-31', 100),  # Macy's Inc; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '57772KAB7': ('2021-11-30', 103.823),  # Maxim Integrated Products Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '69362BBA9': ('2021-10-31', 100),  # PSEG Power LLC; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '695114CP1': ('2021-11-30', 100),  # PacifiCorp; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '008916AP3': ('2021-12-31', 106.381),  # Agrium Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '00912XAQ7': ('2021-12-31', 100),  # Air Lease Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '22003BAK2': ('2021-11-30', 100),  # Corporate Office Properties LP; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '247126AJ4': ('2021-11-30', 100),  # user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '29273RAQ2': ('2021-11-30', 100),  # user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '553794AC2': ('2021-11-30', 100),  # user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '651229AM8': ('2021-11-30', 100),  # Newell Rubbermaid Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '674599CC7': ('2021-12-31', 100),  # Occidental Petroleum Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '682680AQ6': ('2021-11-30', 100),  # ONEOK Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '74005PBA1': ('2021-11-30', 100),  # Praxair Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '75886AAL2': ('2021-12-31', 100),  # Regency Energy Partners LP; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '816851AT6': ('2021-12-31', 100),  # Sempra Energy; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '816851AU3': ('2021-12-31', 100),  # Sempra Energy; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '816851AV1': ('2021-12-31', 100),  # Sempra Energy; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '816851AY5': ('2021-12-31', 100),  # Sempra Energy; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '845437BM3': ('2021-12-31', 100),  # user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '92343VBY9': ('2021-11-30', 100),  # Verizon Communications Inc; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '927804FK5': ('2021-11-30', 100),  # Virginia Electric and Power Co; user-confirmed redemption, 2021-11 month-end proxy (exact day not supplied)
    '22966RAB2': ('2021-12-31', 100),  # CubeSmart LP; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '73755LAL1': ('2021-12-31', 106.045),  # Potash Corporation of Saskatchewan Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '756109AP9': ('2021-12-31', 106.19),  # Realty Income Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '767201AS5': ('2021-12-31', 100),  # Rio Tinto Finance (USA) Ltd; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '101137AN7': ('2022-03-31', 100),  # Boston Scientific Corp; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '55616XAH0': ('2022-04-30', 100),  # Macy's Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '268648AN2': ('2021-10-31', 100),  # EMC Corp; user-confirmed redemption, 2021-10 month-end proxy (exact day not supplied)
    '031162BN9': ('2021-12-31', 100),  # Amgen Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '031162BX7': ('2021-12-31', 100),  # Amgen Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '12189LAH4': ('2021-12-31', 100),  # Burlington Northern Santa Fe LLC; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '302491AR6': ('2021-12-31', 100),  # FMC Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '44107TAU0': ('2021-12-31', 100),  # Host Hotels & Resorts LP; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '615369AB1': ('2021-12-31', 100),  # Moody's Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '651639AN6': ('2021-12-31', 100),  # Newmont Goldcorp Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '65339KAG5': ('2021-12-31', 100),  # NextEra Energy Capital Holdings Inc; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '754907AA1': ('2022-01-31', 100),  # user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '98310WAJ7': ('2021-12-31', 100),  # Wyndham Worldwide Corp; user-confirmed redemption, 2021-12 month-end proxy (exact day not supplied)
    '00507UAR2': ('2022-01-31', 100),  # Allergan Funding SCS; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '037411AZ8': ('2022-01-31', 100),  # user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '042735BD1': ('2022-02-28', 100),  # user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '053332AM4': ('2022-01-31', 100),  # user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '30231GAJ1': ('2022-01-31', 100),  # Exxon Mobil Corp; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '337932AF4': ('2022-01-31', 100),  # FirstEnergy Corp; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '380956AD4': ('2022-01-31', 103.45),  # Goldcorp Inc; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '448055AK9': ('2022-02-28', 100),  # Husky Energy Inc; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '501044CQ2': ('2022-01-31', 100),  # Kroger Co; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '883556BM3': ('2022-02-28', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '96949LAA3': ('2022-01-31', 100),  # Williams Partners LP; user-confirmed redemption, 2022-01 month-end proxy (exact day not supplied)
    '15135UAJ8': ('2022-02-28', 100),  # Cenovus Energy Inc; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '49446RAN9': ('2022-03-31', 100),  # user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '68233JAR5': ('2022-03-31', 100),  # user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '723787AM9': ('2022-02-28', 100),  # Pioneer Natural Resources Company; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '72650RAZ5': ('2022-02-28', 100),  # Plains All American Pipeline LP; user-confirmed redemption, 2022-02 month-end proxy (exact day not supplied)
    '00751YAC0': ('2022-04-30', 100),  # Advance Auto Parts Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '124857AM5': ('2022-03-31', 100),  # CBS Corp; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '151020AS3': ('2022-04-30', 100),  # Celgene Corp; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '250847EJ5': ('2022-03-31', 100),  # Detroit Edison Co; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '30161MAL7': ('2022-03-31', 100),  # Exelon Generation Co LLC; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '402524AE2': ('2022-03-31', 100),  # user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '902494AT0': ('2022-03-31', 100),  # Tyson Foods Inc; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '00206RCM2': ('2022-04-30', 100),  # AT&T Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '00206RBN1': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00206RCE0': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '00206RCN0': ('2022-05-31', 100),  # AT&T Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '55616XAK3': ('2022-04-30', 100),  # Macy's Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '55616XAL1': ('2022-04-30', 100),  # Macy's Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '772739AQ1': ('2022-03-31', 100),  # WestRock Co; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '631103AF5': ('2022-04-30', 100),  # Nasdaq Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '539830BE8': ('2022-05-31', 100),  # Lockheed Martin Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '539830BG3': ('2022-05-31', 100),  # Lockheed Martin Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '78409VAD6': ('2022-04-30', 100),  # S&P Global Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '44106MAQ5': ('2022-06-30', 100),  # Hospitality Properties Trust (Service Properties Trust); user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '92553PAX0': ('2022-03-31', 100),  # Viacom Inc; user-confirmed redemption, 2022-03 month-end proxy (exact day not supplied)
    '958254AB0': ('2022-04-30', 100),  # Western Gas Partners LP; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '00846UAJ0': ('2022-05-31', 101.5),  # Agilent Technologies Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '093662AE4': ('2022-05-31', 100),  # Block Financial LLC; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '124857AP8': ('2022-04-30', 100),  # CBS Corp; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '17252MAL4': ('2022-05-31', 100),  # Cintas Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '278642AE3': ('2022-04-30', 100),  # eBay Inc; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '437076BG6': ('2022-05-31', 100),  # Home Depot Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '670346AM7': ('2022-04-30', 100),  # Nucor Corp; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '745310AF9': ('2022-04-30', 100),  # user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '907818DK1': ('2022-04-30', 100),  # Union Pacific Corp; user-confirmed redemption, 2022-04 month-end proxy (exact day not supplied)
    '126650CK4': ('2022-05-31', 100),  # CVS Health Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '166764AH3': ('2022-05-31', 104.18),  # Chevron Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '26441CAJ4': ('2022-05-31', 100),  # Duke Energy Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '494550BL9': ('2022-06-30', 100),  # Kinder Morgan Energy Partners LP; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '665772CH0': ('2022-05-31', 100),  # user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '713448CX4': ('2022-05-31', 100),  # PepsiCo Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '714294AD7': ('2022-05-31', 100),  # Perrigo Co; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '74005PBB9': ('2022-05-31', 100),  # Praxair Inc; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '744448CF6': ('2022-06-30', 100),  # Public Service Co of Colorado; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '960413AF9': ('2022-05-31', 100),  # Westlake Corp; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '96950FAJ3': ('2022-05-31', 100),  # Williams Partners LP; user-confirmed redemption, 2022-05 month-end proxy (exact day not supplied)
    '012725AC1': ('2022-06-30', 100),  # Albemarle Corp; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '059165EE6': ('2022-07-31', 100),  # Banco Santander SA; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '12189LAL5': ('2022-06-30', 100),  # Burlington Northern Santa Fe LLC; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '189054AU3': ('2022-06-30', 100),  # Clorox Co; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '30212PAJ4': ('2022-06-30', 100),  # user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '337738AM0': ('2022-07-31', 100),  # Schlumberger Finance BV; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '375558BC6': ('2022-07-31', 100),  # Gilead Sciences Inc; user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '571903AK9': ('2022-06-30', 100),  # Marsh & McLennan Cos Inc; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '024836AA6': ('2022-09-30', 100),  # American Campus Communities Operating Partnership LP; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '406216BD2': ('2022-09-30', 100),  # user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '49446RAK5': ('2022-09-30', 100),  # user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '64110DAD6': ('2022-09-30', 100),  # user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '294429AJ4': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '431282AM4': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '712704AA3': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '026874DD6': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '037411BD6': ('2022-10-31', 100),  # Apache Corp; user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '171798AC5': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '256677AC9': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '448579AE2': ('2022-10-31', 100),  # user-confirmed redemption, 2022-10 month-end proxy (exact day not supplied)
    '096630AC2': ('2022-11-30', 100),  # user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '608190AJ3': ('2022-11-30', 100),  # user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '674599CE3': ('2022-11-30', 100),  # user-confirmed redemption, 2022-11 month-end proxy (exact day not supplied)
    '577081AY8': ('2022-12-31', 100),  # user-confirmed redemption, 2022-12 month-end proxy (exact day not supplied)
    '785592AD8': ('2022-12-31', 100),  # user-confirmed redemption, 2022-12 month-end proxy (exact day not supplied)
    '232820AJ9': ('2023-01-31', 100),  # user-confirmed redemption, 2023-01 month-end proxy (exact day not supplied)
    '759509AE2': ('2023-01-31', 100),  # user-confirmed redemption, 2023-01 month-end proxy (exact day not supplied)
    '361841AF6': ('2023-02-28', 100),  # user-confirmed redemption, 2023-02 month-end proxy (exact day not supplied)
    '68268NAL7': ('2023-02-28', 100),  # user-confirmed redemption, 2023-02 month-end proxy (exact day not supplied)
    '44106MAR3': ('2023-03-31', 100),  # Hospitality Properties Trust (Service Properties Trust); user-confirmed redemption, 2023-03 month-end proxy (exact day not supplied)
    '224399AR6': ('2023-04-30', 100),  # user-confirmed redemption, 2023-04 month-end proxy (exact day not supplied)
    '059165EF3': ('2023-05-31', 100),  # Banco Santander SA; user-confirmed redemption, 2023-05 month-end proxy (exact day not supplied)
    '465685AG0': ('2023-06-30', 100),  # ITC Holdings Corp; user-confirmed redemption, 2023-06 month-end proxy (exact day not supplied)
    '682680AR4': ('2023-06-30', 100),  # user-confirmed redemption, 2023-06 month-end proxy (exact day not supplied)
    '629568BB1': ('2023-06-30', 100),  # Nabors Industries; user-confirmed redemption, 2023-06 month-end proxy (exact day not supplied)
    '496902AN7': ('2023-08-31', 100),  # Kinross Gold; user-confirmed redemption, 2023-08 month-end proxy (exact day not supplied)
    '724479AJ9': ('2023-08-31', 100),  # Pitney Bowes; user-confirmed redemption, 2023-08 month-end proxy (exact day not supplied)
    '615369AC9': ('2023-09-30', 100),  # Moody's Corp; user-confirmed redemption, 2023-09 month-end proxy (exact day not supplied)
    '29273RBB4': ('2023-11-30', 100),  # user-confirmed redemption, 2023-11 month-end proxy (exact day not supplied)
    '675232AA0': ('2023-11-30', 100),  # user-confirmed redemption, 2023-11 month-end proxy (exact day not supplied)
    '42225UAB0': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '72925PAD7': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '78409VAK0': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '65473QBA0': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '210518CT1': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '74340XAW1': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '585055AZ9': ('2020-10-31', 100),  # Medtronic Inc; user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '585055BC9': ('2020-10-31', 100.15),  # Medtronic Inc; user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '210371AL4': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '421946AH7': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '594918BG8': ('2020-10-31', 100),  # Microsoft Corp; user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '63307A2G9': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '844741BB3': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '98978VAJ2': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '15189WAG5': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '22003BAJ5': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '22303QAN0': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '67103HAA5': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '743263AR6': ('2020-10-31', 100),  # user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '037411AX3': ('2020-11-30', 100.50),  # Apache Corp; user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '118230AJ0': ('2020-11-30', 100),  # user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '552081AD3': ('2020-11-30', 100),  # user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '72650RAY8': ('2020-11-30', 100),  # user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '907818DG0': ('2020-11-30', 100),  # Union Pacific Corp; user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '854502AC5': ('2020-12-31', 100),  # Stanley Black & Decker Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '009363AM4': ('2020-12-31', 100),  # user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '009363AQ5': ('2020-12-31', 100),  # user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '29717PAJ6': ('2020-12-31', 100),  # user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '58155QAD5': ('2020-12-31', 100),  # user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '62944TAE5': ('2022-06-30', 100),  # user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '693304AP2': ('2022-06-30', 100),  # user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '94106LAY5': ('2022-06-30', 100),  # Waste Management Inc; user-confirmed redemption, 2022-06 month-end proxy (exact day not supplied)
    '942683AF0': ('2022-07-31', 100),  # user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '68268NAJ2': ('2022-07-31', 100),  # user-confirmed redemption, 2022-07 month-end proxy (exact day not supplied)
    '008117AP8': ('2022-08-31', 100),  # user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '024836AB4': ('2022-08-31', 100),  # American Campus Communities Operating Partnership LP; user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '26884ABA0': ('2022-08-31', 100),  # user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '75886AAQ1': ('2022-08-31', 100),  # user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '776696AE6': ('2022-08-31', 100),  # user-confirmed redemption, 2022-08 month-end proxy (exact day not supplied)
    '75625AAD6': ('2022-09-30', 100),  # user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '00287YAP4': ('2022-09-30', 100),  # AbbVie Inc; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '126650BZ2': ('2022-09-30', 100),  # CVS Health Corp; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '166764AB6': ('2022-09-30', 100),  # Chevron Corp; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '594918BH6': ('2022-09-30', 100),  # Microsoft Corp; user-confirmed redemption, 2022-09 month-end proxy (exact day not supplied)
    '260543CH4': ('2020-03-31', 100),  # Dow Chemical Co; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '23317HAA0': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '521865AX3': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '637417AE6': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '80589MAD4': ('2020-03-31', 100),  # SCANA Corp; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '80589MAE2': ('2020-03-31', 100),  # SCANA Corp; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '939653AL5': ('2020-04-30', 100),  # user-confirmed redemption, 2020-04 month-end proxy (exact day not supplied)
    '72925PAC9': ('2020-05-31', 100),  # Plum Creek Timberlands LP; user-confirmed redemption, 2020-05 month-end proxy (exact day not supplied)
    '124857AE3': ('2020-05-31', 100),  # CBS Corp; user-confirmed redemption, 2020-05 month-end proxy (exact day not supplied)
    '364760AK4': ('2020-06-30', 100),  # Gap Inc; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '45866FAC8': ('2020-06-30', 100),  # Intercontinental Exchange Inc; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '12189LAB7': ('2020-06-30', 100),  # Burlington Northern Santa Fe LLC; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '785592AE6': ('2020-06-30', 100),  # user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '03073EAJ4': ('2020-06-30', 100),  # user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '29444UAQ9': ('2020-07-31', 100),  # Equinix Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '828807CU9': ('2020-07-31', 100),  # Simon Property Group LP; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '30161MAH6': ('2020-07-31', 100),  # user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '665772CM9': ('2020-07-31', 100),  # user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '714295AB8': ('2020-07-31', 100),  # user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '278642AC7': ('2020-07-31', 100),  # eBay Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '40414LAG4': ('2020-07-31', 100),  # user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '571903AL7': ('2020-07-31', 100),  # Marsh & McLennan Cos Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '64110DAE4': ('2020-07-31', 100),  # user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '744448CD1': ('2020-07-31', 100),  # Public Service Co of Colorado; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '278642AK9': ('2020-08-31', 100),  # eBay Inc; user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '25389JAK2': ('2020-08-31', 100),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '25389JAL0': ('2020-08-31', 100),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '491674BE6': ('2020-08-31', 100),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '50188FAD7': ('2020-08-31', 100),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '78355HKA6': ('2020-08-31', 100),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '49446RAL3': ('2020-08-31', 101.48),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '50540RAJ1': ('2020-08-31', 100),  # Laboratory Corp of America Holdings; user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '96950FAG9': ('2020-08-31', 100),  # user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '015271AD1': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '294752AH3': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '29717PAD9': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '871829AX5': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '00751YAB2': ('2020-09-30', 100),  # user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '655044AF2': ('2019-10-31', 100),  # Noble Energy Inc; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '828807CF2': ('2019-10-31', 100),  # Simon Property Group LP; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '828807CG0': ('2019-10-31', 100),  # Simon Property Group LP; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '883556AZ5': ('2019-10-31', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '264411AD1': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '44107TAS5': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '53117CAM4': ('2019-10-31', 100),  # Liberty Property Trust; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '714046AE9': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '718549AA6': ('2019-10-31', 100.15),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '90265EAG5': ('2019-11-30', 100),  # UDR Inc; user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '260543CF8': ('2019-11-30', 100),  # Dow Chemical Co; user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '337158AF6': ('2019-11-30', 100),  # user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '40414LAP4': ('2019-11-30', 100),  # HCP Inc / Healthpeak Properties; user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '009363AP7': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '260003AJ7': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '26884AAY9': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '29250RAV8': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '413875AQ8': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '460146CG6': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '695156AP4': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '78409VAJ3': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '98389BAM2': ('2019-12-31', 100),  # user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '31620MAP1': ('2020-01-31', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '31620MAQ9': ('2020-01-31', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '758202AK1': ('2020-01-31', 100),  # RELX Capital Inc; user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '81618TAB6': ('2020-01-31', 100),  # user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '884903BK0': ('2020-01-31', 103.441),  # user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '024836AC2': ('2020-01-31', 100),  # American Campus Communities Operating Partnership LP; user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '74834LAW0': ('2020-01-31', 100),  # user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '756109AL8': ('2020-01-31', 100),  # user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '912920AC9': ('2020-01-31', 100),  # user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '912920AG0': ('2020-01-31', 100),  # user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '19122TAE9': ('2020-02-29', 100),  # user-confirmed redemption, 2020-02 month-end proxy (exact day not supplied)
    '19122TAB5': ('2020-02-29', 100),  # user-confirmed redemption, 2020-02 month-end proxy (exact day not supplied)
    '29273RAX7': ('2020-02-29', 100),  # user-confirmed redemption, 2020-02 month-end proxy (exact day not supplied)
    '53117CAR3': ('2020-02-29', 100),  # Liberty Property Trust; user-confirmed redemption, 2020-02 month-end proxy (exact day not supplied)
    '75886AAK4': ('2020-02-29', 100),  # user-confirmed redemption, 2020-02 month-end proxy (exact day not supplied)
    '031162BG4': ('2020-03-31', 100),  # Amgen Inc; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '26441YAV9': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '482480AD2': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '53117CAN2': ('2020-03-31', 100),  # Liberty Property Trust; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '53117CAQ5': ('2020-03-31', 100),  # Liberty Property Trust; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '918204AV0': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '939648AB7': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '05348EAP4': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '05348EAS8': ('2020-03-31', 100),  # user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '125509BP3': ('2020-03-31', 100),  # Cigna; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '002824BL3': ('2018-10-31', 100),  # Abbott Laboratories; user-confirmed redemption, 2018-10 month-end proxy (exact day not supplied)
    '0258M0EK1': ('2019-04-30', 100),  # American Express Credit Corp; user-confirmed redemption, 2019-04 month-end proxy (exact day not supplied)
    '25389JAN6': ('2019-07-31', 100),  # Digital Realty Trust LP; user-confirmed redemption, 2019-07 month-end proxy (exact day not supplied)
    '07177MAD5': ('2019-08-31', 100),  # Baxalta Inc; user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '42225UAE4': ('2019-09-30', 100),  # Healthcare Trust of America Holdings LP; user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '91529YAM8': ('2019-10-31', 100),  # Unum Group; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '035242AJ5': ('2019-10-31', 100),  # Anheuser-Busch InBev Finance Inc; user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '06051GGB9': ('2019-11-30', 100),  # Bank of America Corp; user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '002824BD1': ('2019-12-31', 100),  # Abbott Laboratories; user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '92340LAB5': ('2019-12-31', 100),  # VEREIT Operating Partnership LP; user-confirmed redemption, 2019-12 month-end proxy (exact day not supplied)
    '31620MAS5': ('2020-01-31', 100),  # Fidelity National Information Services Inc; user-confirmed redemption, 2020-01 month-end proxy (exact day not supplied)
    '0258M0EE5': ('2020-02-29', 100),  # American Express Credit Corp; user-confirmed redemption, 2020-02 month-end proxy (exact day not supplied)
    '031162CG3': ('2020-03-31', 100),  # Amgen Inc; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '30219GAL2': ('2020-03-31', 100),  # Express Scripts Holding Co; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '361841AG4': ('2020-03-31', 100),  # GLP Capital LP / GLP Financing II Inc; user-confirmed redemption, 2020-03 month-end proxy (exact day not supplied)
    '26483EAG5': ('2019-03-31', 100),  # user-confirmed redemption, 2019-03 month-end proxy (exact day not supplied)
    '929043AG2': ('2019-03-31', 100.82),  # user-confirmed redemption, 2019-03 month-end proxy (exact day not supplied)
    '78572XAE1': ('2019-06-30', 100),  # Sabra Health Care REIT; user-confirmed redemption, 2019-06 month-end proxy (exact day not supplied)
    '811065AB7': ('2019-06-30', 100),  # user-confirmed redemption, 2019-06 month-end proxy (exact day not supplied)
    '25179MAK9': ('2019-07-31', 100),  # Devon Energy Corp; user-confirmed redemption, 2019-07 month-end proxy (exact day not supplied)
    '25179MAP8': ('2019-07-31', 100),  # Devon Energy Corp; user-confirmed redemption, 2019-07 month-end proxy (exact day not supplied)
    '25389JAJ5': ('2019-07-31', 100),  # Digital Realty Trust LP; user-confirmed redemption, 2019-07 month-end proxy (exact day not supplied)
    '260543CC5': ('2019-07-31', 100),  # Dow Chemical Co; user-confirmed redemption, 2019-07 month-end proxy (exact day not supplied)
    '585055AV8': ('2019-08-31', 103.426),  # Medtronic Inc; user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '585055AX4': ('2019-08-31', 100),  # Medtronic Inc; user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '14042E4A5': ('2019-08-31', 100),  # user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '015271AC3': ('2019-08-31', 100),  # user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '015271AF6': ('2019-08-31', 100),  # user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '92276MBB0': ('2019-08-31', 100),  # user-confirmed redemption, 2019-08 month-end proxy (exact day not supplied)
    '90265EAH3': ('2019-09-30', 100),  # UDR Inc; user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '883556BC5': ('2019-09-30', 100),  # Thermo Fisher Scientific Inc; user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '42217KAU0': ('2019-09-30', 100),  # user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '42217KAW6': ('2019-09-30', 100),  # user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '10112RAR5': ('2019-09-30', 103.9),  # user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '29380TAT2': ('2019-09-30', 100),  # user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '48203RAH7': ('2019-09-30', 100),  # user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '92276MAX3': ('2019-09-30', 100),  # user-confirmed redemption, 2019-09 month-end proxy (exact day not supplied)
    '53217VAE9': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '565849AN6': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '126408GT4': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '12673PAF2': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '133131AR3': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '235851AP7': ('2019-10-31', 100),  # user-confirmed redemption, 2019-10 month-end proxy (exact day not supplied)
    '023135AL0': ('2019-11-30', 100),  # Amazon.com Inc; user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '057224BC0': ('2019-11-30', 102.53),  # user-confirmed redemption, 2019-11 month-end proxy (exact day not supplied)
    '002824BK5': ('2019-02-28', 100.113),  # Abbott Laboratories; user-confirmed redemption, 2019-02 month-end proxy (exact day not supplied)
    '22160KAJ4': ('2020-05-31', 100),  # Costco Wholesale Corp; user-confirmed redemption, 2020-05 month-end proxy (exact day not supplied)
    '00206RCR1': ('2020-06-30', 100),  # AT&T Inc; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '00206RCZ3': ('2020-06-30', 100),  # AT&T Inc; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '20030NBV2': ('2020-06-30', 100),  # Comcast Corp; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '615369AN5': ('2020-06-30', 100),  # Moody's Corp; user-confirmed redemption, 2020-06 month-end proxy (exact day not supplied)
    '71429MAA3': ('2020-07-31', 100),  # Perrigo Finance Unlimited Co; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '00206RDN9': ('2020-07-31', 100),  # AT&T Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '22822VAA9': ('2020-07-31', 100),  # Crown Castle International Corp; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '22822VAD3': ('2020-07-31', 100),  # Crown Castle International Corp; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '94106LBF5': ('2020-07-31', 101),  # Waste Management Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '94106LBG3': ('2020-07-31', 101),  # Waste Management Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '94106LBH1': ('2020-07-31', 101),  # Waste Management Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '94106LBJ7': ('2020-07-31', 101),  # Waste Management Inc; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '03027XAH3': ('2020-07-31', 100),  # American Tower Corp; user-confirmed redemption, 2020-07 month-end proxy (exact day not supplied)
    '302445AD3': ('2020-08-31', 100),  # FLIR Systems Inc; user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '46623EKG3': ('2020-08-31', 100),  # JPMorgan Chase & Co; user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '65473PAF2': ('2020-08-31', 100),  # NiSource Inc; user-confirmed redemption, 2020-08 month-end proxy (exact day not supplied)
    '00507VAL3': ('2020-09-30', 100),  # Activision Blizzard Inc; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '42824CAG4': ('2020-09-30', 100),  # Hewlett Packard Enterprise Co; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '00507VAH2': ('2020-09-30', 100),  # Activision Blizzard Inc; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '00206RCS9': ('2020-09-30', 100),  # AT&T Inc; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '574599BK1': ('2020-09-30', 100),  # Masco Corp; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '20605PAG6': ('2020-09-30', 103.281),  # Concho Resources Inc; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '039483BP6': ('2020-09-30', 100),  # Archer Daniels Midland Co; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '20030NBR1': ('2020-09-30', 100),  # Comcast Corp; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '615369AG0': ('2020-09-30', 100),  # Moody's Corp; user-confirmed redemption, 2020-09 month-end proxy (exact day not supplied)
    '46625HRT9': ('2020-10-31', 100),  # JPMorgan Chase & Co; user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '50077LAJ5': ('2020-10-31', 100),  # Kraft Heinz Foods Co; user-confirmed redemption, 2020-10 month-end proxy (exact day not supplied)
    '34959JAF5': ('2020-11-30', 100),  # Fortive Corp; user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '38145GAG5': ('2020-11-30', 100),  # Goldman Sachs Group Inc; user-confirmed redemption, 2020-11 month-end proxy (exact day not supplied)
    '609207AQ8': ('2020-12-31', 100),  # Mondelez International Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '98389BAT7': ('2020-12-31', 100),  # Xcel Energy Inc; user-confirmed redemption, 2020-12 month-end proxy (exact day not supplied)
    '767201AN6': ('2018-04-19', 104.064),  # Rio Tinto Finance (USA) Limited; issuer/SEC-confirmed settlement and consideration (20 April 2018, EX-99.23); historical FINRA record unavailable
    '767201AQ9': ('2018-04-19', 102.789),  # Rio Tinto Finance (USA) Limited; issuer/SEC-confirmed settlement and consideration (20 April 2018, EX-99.23); historical FINRA record unavailable
    '76720AAC0': ('2018-04-19', 102.490),  # Rio Tinto Finance (USA) plc; issuer/SEC-confirmed settlement and consideration (20 April 2018, EX-99.23); historical FINRA record unavailable
    '76720AAF3': ('2018-04-19', 100.115),  # Rio Tinto Finance (USA) plc; issuer/SEC-confirmed settlement and consideration (20 April 2018, EX-99.23); also user-confirmed via FINRA
    '912920AM7': ('2018-09-30', 100),  # user-confirmed redemption, 2018-09 month-end proxy (exact day not supplied)
    '92276MAW5': ('2018-09-30', 100),  # user-confirmed redemption, 2018-09 month-end proxy (exact day not supplied)
    '637417AD8': ('2018-10-31', 106.08),  # user-confirmed redemption, 2018-10 month-end proxy (exact day not supplied)
    '790849AJ2': ('2018-10-31', 100),  # St Jude Medical Inc; user-confirmed redemption, 2018-10 month-end proxy (exact day not supplied)
    '553794AB4': ('2018-11-30', 100),  # user-confirmed redemption, 2018-11 month-end proxy (exact day not supplied)
    '40414LAF6': ('2018-11-30', 100),  # HCP Inc / Healthpeak Properties; user-confirmed redemption, 2018-11 month-end proxy (exact day not supplied)
    '651229AP1': ('2018-11-30', 100),  # Newell Brands Inc; user-confirmed redemption, 2018-11 month-end proxy (exact day not supplied)
    '25746UCA5': ('2018-12-31', 100),  # Dominion Energy Inc; user-confirmed redemption, 2018-12 month-end proxy (exact day not supplied)
    '25746UCB3': ('2018-12-31', 100),  # Dominion Energy Inc; user-confirmed redemption, 2018-12 month-end proxy (exact day not supplied)
    '68235PAD0': ('2018-12-31', 100),  # ONE Gas Inc; user-confirmed redemption, 2018-12 month-end proxy (exact day not supplied)
    '10112RAQ7': ('2018-12-31', 102.28),  # user-confirmed redemption, 2018-12 month-end proxy (exact day not supplied)
    '55336VAC4': ('2018-12-31', 100),  # MPLX LP; user-confirmed redemption, 2018-12 month-end proxy (exact day not supplied); earlier review flagged potential security classification discrepancy
    '615369AD7': ('2019-01-31', 100),  # Moody's Corp; user-confirmed redemption, 2019-01 month-end proxy (exact day not supplied)
    '500255AR5': ('2019-01-31', 100),  # Kohl's Corp; user-confirmed redemption, 2019-01 month-end proxy (exact day not supplied); earlier public-record review suggested subsequent holdings, verify discrepancy
    '790849AM5': ('2019-02-28', 100),  # St Jude Medical Inc; user-confirmed redemption, 2019-02 month-end proxy (exact day not supplied)
    '842587CL9': ('2019-02-28', 100),  # Southern Co; user-confirmed redemption, 2019-02 month-end proxy (exact day not supplied)
    '552081AG6': ('2019-02-28', 100),  # LyondellBasell; user-confirmed redemption, 2019-02 month-end proxy (exact day not supplied)
    '124857AL7': ('2019-03-31', 100),  # CBS Corp; user-confirmed redemption, 2019-03 month-end proxy (exact day not supplied)
}

# Other reviewed bonds not confirmed as early redemptions.
NOT_REDEEMED_EARLY = {
    '25470DAT6': 'Discovery Communications LLC - ineligible per manual audit',
    '92343VDC5': 'Verizon Communications Inc - ineligible per manual audit',
    '91087BAY6': 'United Mexican States - ineligible per manual audit',
    '91087BAZ3': 'United Mexican States - ineligible per manual audit',
    '91087BBA7': 'United Mexican States - ineligible per manual audit',
    '91087BBB5': 'United Mexican States - ineligible per manual audit',
    '91087BBC3': 'United Mexican States - ineligible per manual audit',
    '91087BBD1': 'United Mexican States - ineligible per manual audit',
    '559080AL0': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AM8': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AN6': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AP1': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AQ9': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '035242AM8': 'Anheuser-Busch InBev Finance Inc - ineligible per manual audit',
    '035242AN6': 'Anheuser-Busch InBev Finance Inc - ineligible per manual audit',
    '29336TAE0': 'EnLink Midstream LLC - ineligible per manual audit',
    '20605PAJ0': 'Concho Resources Inc - ineligible per manual audit',
    '84861TAG3': 'Spirit Realty LP - ineligible per manual audit',
    '03349MAB1': 'Andeavor - ineligible per manual audit',
    '92343VDU5': 'Verizon Communications Inc - ineligible per manual audit',
    '92343VDV3': 'Verizon Communications Inc - ineligible per manual audit',
    '26885BAE0': 'EQM Midstream Partners LP - ineligible per manual audit',
    '485170AQ7': 'Kansas City Southern - ineligible per manual audit',
    '485170BC7': 'Kansas City Southern - ineligible per manual audit',
    '84861TAJ7': 'Spirit Realty LP - ineligible per manual audit',
    '264414AX1': 'Duke Realty Limited Partnership - ineligible per manual audit',
    '92340LAC3': 'VEREIT Operating Partnership LP - ineligible per manual audit',
    '09857LAR9': 'Booking Holdings Inc - ineligible per manual audit',
    '161175CM4': 'Charter Communications Operating LLC - ineligible per manual audit',
    '837004CK4': 'Dominion Energy South Carolina Inc - ineligible per manual audit',
    '517834AG2': 'Las Vegas Sands Corp - ineligible per manual audit',
    '78349AAC7': 'RWJ Barnabas Health Inc - ineligible per manual audit',
    '29336TAA8': 'EnLink Midstream LLC - ineligible per manual audit',
    '29336UAG2': 'EnLink Midstream Partners LP - ineligible per manual audit',
    '103730BF6': 'BP Capital Markets America Inc - ineligible per manual audit',
    '53227JAD6': 'Life Storage LP - ineligible per manual audit',
    '31572UAF3': 'Fibria Overseas Finance Ltd - ineligible per manual audit',
    '00217GAA1': 'Aptiv PLC - ineligible per manual audit',
    '20030NDZ1': 'Comcast Corporation - ineligible per manual audit',
    '10373QBF6': 'BP Capital Markets America Inc - ineligible per manual audit',
    '032511BN6': 'Anadarko Petroleum Corporation - ineligible per manual audit',
    '92340LAA7': 'VEREIT Operating Partnership LP - ineligible per manual audit',
    '92340LAD1': 'VEREIT Operating Partnership LP - ineligible per manual audit',
    '92343VDR2': 'Verizon Communications Inc - ineligible per manual audit',
    '92857WBJ8': 'Vodafone Group PLC - ineligible per manual audit',
    '29336UAF4': 'EnLink Midstream Partners LP - ineligible per manual audit',
    '723787AV9': 'Pioneer Natural Resources Company - ineligible per manual audit',
    '92343VDS0': 'Verizon Communications Inc - ineligible per manual audit',
    '71654QCB6': 'Petróleos Mexicanos (PEMEX) - ineligible per manual audit',
    '25470DAD1': 'Discovery Communications LLC - ineligible per manual audit',
    '25470DAG4': 'Discovery Communications LLC - ineligible per manual audit',
    '25470DAJ8': 'Discovery Communications LLC - ineligible per manual audit',
    '92343VBT0': 'Verizon Communications Inc - ineligible per manual audit',
    '92343VCR3': 'Verizon Communications Inc - ineligible per manual audit',
    '125896BM1': 'CMS Energy Corporation - ineligible per manual audit',
    '302154EA3': 'Export-Import Bank of Korea - ineligible per manual audit',
    '302154EB1': 'Export-Import Bank of Korea - ineligible per manual audit',
    '302154EC9': 'Export-Import Bank of Korea - ineligible per manual audit',
    '559080AJ5': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AC0': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AF3': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '559080AG1': 'Magellan Midstream Partners LP - ineligible per manual audit',
    '69352PAH6': 'PPL Capital Funding Inc - ineligible per manual audit',
    '29364WAK4': 'Entergy Louisiana LLC - ineligible per manual audit',
    '337932AC1': 'FirstEnergy Corp - ineligible per manual audit',
    '73755LAK3': 'Potash Corporation of Saskatchewan Inc - ineligible per manual audit',
    '71654QBW1': 'Petróleos Mexicanos (PEMEX) - ineligible per manual audit',
    '92343VAW4': 'Verizon Communications Inc - ineligible per manual audit',
    '92343VBS2': 'Verizon Communications Inc - ineligible per manual audit',
    '92344GAX4': 'Verizon Communications Inc - ineligible per manual audit',
    '00507UAU5': 'Allergan Funding SCS - ineligible per manual audit',
    '774341AF8': 'Rockwell Collins Inc - ineligible per manual audit',
    '29336UAC1': 'EnLink Midstream Partners LP - ineligible per manual audit',
    '29336UAD9': 'EnLink Midstream Partners LP - ineligible per manual audit',
    '008916AN8': 'Agrium Inc - ineligible per manual audit',
    '31410HAQ4': 'Macy\'s Inc - ineligible per manual audit',
    '302154EM7': 'Export-Import Bank of Korea - ineligible per manual audit',
    '92343VAK0': 'Verizon Communications Inc - ineligible per manual audit',
    '92343VCK8': 'Verizon Communications Inc - ineligible per manual audit',
    '92343VCM4': 'Verizon Communications Inc - ineligible per manual audit',
    '92343VCX0': 'Verizon Communications Inc - ineligible per manual audit',
    '931422AK5': 'Walgreen Co - ineligible per manual audit',
    '884903BM6': 'Thomson Reuters Corporation - ineligible per manual audit',
    '69352PAJ2': 'PPL Capital Funding Inc - ineligible per manual audit',
    '302154ED7': 'Export-Import Bank of Korea - ineligible per manual audit',
    '302154EE5': 'Export-Import Bank of Korea - ineligible per manual audit',
    '690732AE2': 'Owens & Minor Inc - ineligible per manual audit',
    '12513GBA6': 'CDW LLC - ineligible per manual audit',
    '302154EG0': 'Export-Import Bank of Korea - ineligible per manual audit',
    '52107QAG0': 'Lazard Group LLC - ineligible per manual audit',
    '125509BQ1': 'Cigna Holding Company - ineligible per manual audit',
    '232820AK6': 'Cytec Industries Inc - ineligible per manual audit',
    '302154EJ4': 'Export-Import Bank of Korea - ineligible per manual audit',
    '302154EK1': 'Export-Import Bank of Korea - ineligible per manual audit',
    '302154EL9': 'Export-Import Bank of Korea - ineligible per manual audit',
    '92343VAP9': 'Verizon Communications Inc - ineligible per manual audit',
    '29082HAB8': 'Embraer Netherlands Finance BV - ineligible per manual audit',
    '636180BM2': 'National Fuel Gas Company - ineligible per manual audit',
    '92343VAF1': 'Verizon Communications Inc - ineligible per manual audit',
    '110122DA3': 'Bristol Myers Squibb Co - ineligible per manual audit',
    '44932HAC7': 'IBM Credit LLC - ineligible per manual audit',
    '25470DAS8': 'Discovery Communications LLC - ineligible per manual audit',
    '78409VBL7': 'S&P Global Inc - ineligible per manual audit',
    '78409VBM5': 'S&P Global Inc - ineligible per manual audit',
    '655044AN5': 'Noble Energy Inc - ineligible per manual audit',
    '20605PAL5': 'Concho Resources Inc - ineligible per manual audit',
    '907818EX2': 'Union Pacific Corp - ineligible per manual audit',
    '74435KAB1': 'Prudential PLC - ineligible per manual audit',
    '487836BV9': 'Kellogg Co - ineligible per manual audit',
    '02209SBA0': 'Altria Group Inc - ineligible per manual audit',
    '11135FAX9': 'Broadcom Inc - ineligible per manual audit',
    '125523AE0': 'Cigna Corp - ineligible per manual audit',
    '125523BR0': 'Cigna Corp - ineligible per manual audit',
    '44932HAH6': 'IBM Credit LLC - ineligible per manual audit',
    '44932HAM5': 'IBM Credit LLC - ineligible per manual audit',
    '23355LAA4': 'DXC Technology Co - ineligible per manual audit',
    '754730AE9': 'Raymond James Financial Inc - ineligible per manual audit',
    '15189TAT4': 'CenterPoint Energy Inc - ineligible per manual audit',
    '939648AE1': 'Washington Prime Group LP - ineligible per manual audit',
    '191216BW9': 'Coca-Cola Co - ineligible per manual audit',
    '191216BZ2': 'Coca-Cola Co - ineligible per manual audit',
    '92343VDQ4': 'Verizon Communications Inc - ineligible per manual audit',
    '233331BB2': 'DTE Energy Co - ineligible per manual audit',
    '10373QAJ9': 'BP Capital Markets America Inc - ineligible per manual audit',
    '26614NAA0': 'DuPont de Nemours Inc - ineligible per manual audit',
    '37045XCW4': 'General Motors Financial Co Inc - ineligible per manual audit',
    '31428XBU9': 'FedEx Corp - ineligible per manual audit',
    '23355LAF3': 'DXC Technology Co - ineligible per manual audit',
    '05531FAX1': 'BB&T Corp - ineligible per manual audit',
    '65339KBF6': 'NextEra Energy Capital Holdings Inc - ineligible per manual audit',
    '91913YAX8': 'Valero Energy Corp - ineligible per manual audit',
    '377372AL1': 'GlaxoSmithKline Capital Inc - ineligible per manual audit',
    '78486QAE1': 'SVB Financial Group - ineligible per manual audit',
    '78486QAF8': 'SVB Financial Group - ineligible per manual audit',
    '78486QAH4': 'SVB Financial Group - ineligible per manual audit',
    '78486QAL5': 'SVB Financial Group - ineligible per manual audit',
    '00206RHP0': 'AT&T Inc - ineligible per manual audit',
    '10373QAL4': 'BP Capital Markets America Inc - ineligible per manual audit',
    '867224AC1': 'Suncor Energy Inc - ineligible per manual audit',
    '37045VAW0': 'General Motors Corp - ineligible per manual audit',
    '035242AA4': 'Anheuser-Busch InBev Finance Inc - ineligible per manual audit',
    '035242AE6': 'Anheuser-Busch InBev Finance Inc - ineligible per manual audit',
    '19416QDY3': 'Colgate-Palmolive Co - ineligible per manual audit',
    '19416QDZ0': 'Colgate-Palmolive Co - ineligible per manual audit',
    '962166BW3': 'Weyerhaeuser Co - ineligible per manual audit',
    '26884LAB5': 'EQT Corp - ineligible per manual audit',
    '25470DAE9': 'Discovery Communications LLC - ineligible per manual audit',
    '74005PAY0': 'Praxair Inc - ineligible per manual audit',
    '74005PAZ7': 'Praxair Inc - ineligible per manual audit',
    '899896AC8': 'Tupperware Brands Corp - ineligible per manual audit',
    '92343VCC6': 'Verizon Communications Inc - ineligible per manual audit',
    '984121CD3': 'Xerox Corp - ineligible per manual audit',
    '00772BAF8': 'AerCap Ireland Capital Ltd / AerCap Global Aviation Trust - ineligible per manual audit',
    '05565QBU1': 'BP Capital Markets PLC - ineligible per manual audit',
    '05565QCZ9': 'BP Capital Markets PLC - ineligible per manual audit',
    '48203RAG9': 'Issuer unverified - ineligible per manual audit',
    '361448AL7': 'GATX Corp - ineligible per manual audit',
    '075887BA6': 'Becton Dickinson & Co - ineligible per manual audit',
    '151020AJ3': 'Celgene Corp - ineligible per manual audit',
    '205363AN4': 'Computer Sciences Corp - ineligible per manual audit',
    '191216AZ3': 'Coca-Cola Co - ineligible per manual audit',
    '191216BE9': 'Coca-Cola Co - ineligible per manual audit',
    '03524BAE6': 'Issuer unverified - ineligible per manual audit',
    '228227BD5': 'Issuer unverified - ineligible per manual audit',
    '30219GAF5': 'Express Scripts Holding Co - ineligible per manual audit',
    '35177PAW7': 'Issuer unverified - ineligible per manual audit',
    '460690BH2': 'Issuer unverified - ineligible per manual audit',
    '460690BK5': 'Issuer unverified - ineligible per manual audit',
    '754730AD1': 'Raymond James Financial Inc - ineligible per manual audit',
    '00105SAL6': 'Issuer unverified - ineligible per manual audit',
    '31428XAS5': 'FedEx Corp - ineligible per manual audit',
    '31428XAY2': 'FedEx Corp - ineligible per manual audit',
    '31428XBC9': 'FedEx Corp - ineligible per manual audit',
    '681919AZ9': 'Issuer unverified - ineligible per manual audit',
    '92343VBR4': 'Verizon Communications Inc - ineligible per manual audit',
    '620076BC2': 'Motorola Solutions Inc - ineligible per manual audit',
    '31572UAE6': 'Fibria Overseas Finance Ltd - ineligible per manual audit',
    '74432QBZ7': 'Prudential Financial Inc - ineligible per manual audit',
    '14149YAV0': 'Cardinal Health Inc - ineligible per manual audit',
    '191216BS8': 'Coca-Cola Co - ineligible per manual audit',
    '50540RAP7': 'Issuer unverified - ineligible per manual audit',
    '90131HBZ7': '21st Century Fox America Inc - ineligible per manual audit',
    '00772BAM3': 'AerCap Ireland Capital Ltd / AerCap Global Aviation Trust - ineligible per manual audit',
    '00928QAN1': 'Issuer unverified - ineligible per manual audit',
    '04621XAF5': 'Issuer unverified - ineligible per manual audit',
    '05565QBZ0': 'BP Capital Markets PLC - ineligible per manual audit',
    '25470DAF6': 'Discovery Communications LLC - ineligible per manual audit',
    '428236BQ5': 'Issuer unverified - ineligible per manual audit',
    '428236BV4': 'Issuer unverified - ineligible per manual audit',
    '59156RBF4': 'Issuer unverified - ineligible per manual audit',
    '832696AH1': 'Issuer unverified - ineligible per manual audit',
    '87938WAR4': 'Issuer unverified - ineligible per manual audit',
    '92936MAC1': 'Issuer unverified - ineligible per manual audit',
    '298785JP2': 'European Investment Bank - ineligible per manual audit',
    '772739AL2': 'Issuer unverified - ineligible per manual audit',
    '026874CU9': 'American International Group Inc - ineligible per manual audit',
    '85771PAF9': 'Equinor ASA - ineligible per manual audit',
    '02364WBD6': 'America Movil SAB de CV - ineligible per manual audit',
    '03027XAA8': 'Issuer unverified - ineligible per manual audit',
    '26864BAN2': 'Issuer unverified - ineligible per manual audit',
    '460146CL5': 'International Paper Co - ineligible per manual audit',
    '69362BAJ1': 'PSEG Power LLC - ineligible per manual audit',
    '03835VAD8': 'Issuer unverified - ineligible per manual audit',
    '472319AL6': 'Issuer unverified - ineligible per manual audit',
    '822582AS1': 'Shell International Finance BV - ineligible per manual audit',
    '822582AV4': 'Shell International Finance BV - ineligible per manual audit',
    '822582AX0': 'Shell International Finance BV - ineligible per manual audit',
    '101137AQ0': 'Boston Scientific Corp - ineligible per manual audit',
    '101137AR8': 'Boston Scientific Corp - ineligible per manual audit',
    '404121AF2': 'HCA Inc - ineligible per manual audit',
    '20030NBJ9': 'Comcast Corp - ineligible per manual audit',
    '74164MAA6': 'Primerica Inc - ineligible per manual audit',
    '373334JX0': 'Georgia Power Co - ineligible per manual audit',
    '12572QAE5': 'CME Group Inc - ineligible per manual audit',
    '134429AY5': 'Campbell Soup Co - ineligible per manual audit',
    '14987BAE3': 'Issuer unverified - ineligible per manual audit',
    '361448AN3': 'GATX Corp - ineligible per manual audit',
    '46132FAA8': 'Invesco Finance PLC - ineligible per manual audit',
    '05565QCD8': 'BP Capital Markets PLC - ineligible per manual audit',
    '05565QCJ5': 'BP Capital Markets PLC - ineligible per manual audit',
    '05565QCP1': 'BP Capital Markets PLC - ineligible per manual audit',
    '05565QCS5': 'BP Capital Markets PLC - ineligible per manual audit',
    '05565QDA3': 'BP Capital Markets PLC - ineligible per manual audit',
    '45866FAA2': 'Intercontinental Exchange Inc - ineligible per manual audit',
    '577778CR7': 'Mattel Inc - ineligible per manual audit',
    '651587AF4': 'Newmont Mining Corp - ineligible per manual audit',
    '00772BAP6': 'AerCap Ireland Capital Ltd / AerCap Global Aviation Trust - ineligible per manual audit',
    '466313AG8': 'Issuer unverified - ineligible per manual audit',
    '053807AR4': 'Avnet Inc - ineligible per manual audit',
    '21036PAL2': 'Constellation Brands Inc - ineligible per manual audit',
    '585055BS4': 'Medtronic Inc - ineligible per manual audit',
    '10553YAF2': 'Braskem Finance - ineligible per manual audit (not callable/DNE)',
    '04621WAC4': 'Assured Guaranty US Holdings - ineligible per manual audit',
    '91915WAB8': 'Validus Holdings - ineligible per manual audit',
    '91529YAK2': 'Issuer unverified - ineligible per manual audit',
    '001055AM4': 'Issuer unverified - ineligible per manual audit',
    '278062AC8': 'Issuer unverified - ineligible per manual audit',
    '377372AH0': 'Issuer unverified - ineligible per manual audit',
    '780153AU6': 'Issuer unverified - ineligible per manual audit',
    '001055AP7': 'Issuer unverified - ineligible per manual audit',
    '920355AJ3': 'Issuer unverified - ineligible per manual audit (not callable/data error)',
    '25470DAH2': 'Issuer unverified - ineligible per manual audit',
    '33938EAS6': 'Issuer unverified - ineligible per manual audit',
    '713409AC4': 'Issuer unverified - ineligible per manual audit',
    '04522KAF3': 'Issuer unverified - ineligible per manual audit (not callable/DNE)',
    '04522KAH9': 'Issuer unverified - ineligible per manual audit (not callable/DNE)',
    '37045VAE0': 'Issuer unverified - ineligible per manual audit',
    '59156RBB3': 'Issuer unverified - ineligible per manual audit',
    '45687AAJ1': 'Issuer unverified - ineligible per manual audit',
    '74435KAA3': 'Prudential PLC - ineligible per manual audit (not callable/DNE)',
    '78486QAD3': 'SVB Financial Group - ineligible per manual audit (not callable/DNE)',
    '075896AB6': 'Bed Bath & Beyond - ineligible per manual audit (not callable/DNE)',
    '075896AC4': 'Bed Bath & Beyond - ineligible per manual audit (not callable/DNE)',
    '373298CF3': 'Issuer unverified - ineligible per manual audit (not callable/DNE)',
    '225433AC5': 'Credit Suisse Group Funding - ineligible per manual audit (not callable/DNE)',
    '225433AF8': 'Credit Suisse Group Funding - ineligible per manual audit (not callable/DNE)',
    '225433AR2': 'Credit Suisse Group Funding Guernsey Ltd - ineligible per manual audit (not callable/DNE)',
    '279158AC3': 'Issuer unverified - ineligible per manual audit (not callable/DNE)',
    '29082HAA0': 'Embraer Netherlands Finance - ineligible per manual audit (not callable/DNE)',
    '29365PAP7': 'Issuer unverified - ineligible per manual audit (not callable/DNE)',
    '620076BB4': 'Issuer unverified - ineligible per manual audit',
    '585055BR6': 'Medtronic Inc - ineligible per manual audit',
    '854502AD3': 'Stanley Black & Decker Inc - ineligible per manual audit',
    '717081DS9': 'Pfizer Inc - ineligible per manual audit',
    '98420EAC9': 'XL Group / XLIT - ineligible per manual audit',
    '191216AV2': 'Coca-Cola Co - ineligible per manual audit',
    '075887AW9': 'Issuer unverified - ineligible per manual audit',
    '126117AR1': 'Issuer unverified - ineligible per manual audit',
    '20030NBD2': 'Comcast Corp - ineligible per manual audit',
    '20030NBF7': 'Comcast Corp - ineligible per manual audit',
    '278865AL4': 'Issuer unverified - ineligible per manual audit',
    '63946BAH3': 'Issuer unverified - ineligible per manual audit',
    '747262AH6': 'Issuer unverified - ineligible per manual audit (not callable/DNE)',
    '760761AD8': 'Issuer unverified - ineligible per manual audit',
    '59151KAG3': 'Issuer unverified - ineligible per manual audit',
    '12505JAA1': 'CBL & Associates - ineligible per manual audit (not callable/DNE)',
    '12505JAB9': 'CBL & Associates - ineligible per manual audit (not callable/DNE)',
    '472319AH5': 'Issuer unverified - ineligible per manual audit',
    '690732AD4': 'Issuer unverified - ineligible per manual audit',
    '74834LAS9': 'Issuer unverified - ineligible per manual audit',
    '761713BF2': 'Issuer unverified - ineligible per manual audit',
    '001055AL6': 'Issuer unverified - ineligible per manual audit',
    '577778CB7': 'Issuer unverified - ineligible per manual audit',
    '651290AQ1': 'Issuer unverified - ineligible per manual audit',
    '931422AH2': 'Issuer unverified - ineligible per manual audit',
    '09062XAE3': 'Issuer unverified - ineligible per manual audit',
    '71343PAC5': 'Issuer unverified - ineligible per manual audit',
    '021441AF7': 'Issuer unverified - ineligible per manual audit',
    '053807AQ6': 'Avnet Inc - ineligible per manual audit',
    '00206RAX0': 'AT&T Inc - ineligible per manual audit',
    '00206RAZ5': 'AT&T Inc - ineligible per manual audit',
    '038222AF2': 'Applied Materials Inc - ineligible per manual audit',
    '038222AH8': 'Applied Materials Inc - ineligible per manual audit',
    '887317AN5': 'Time Warner Inc - ineligible per manual audit',
    '00206RBD3': 'AT&T Inc - ineligible per manual audit',
    '03523TBB3': 'Anheuser-Busch InBev - ineligible per manual audit',
    '03523TBP2': 'Anheuser-Busch InBev - ineligible per manual audit',
    '887317AQ8': 'Time Warner Inc - ineligible per manual audit',
    '63946BAE0': 'NBCUniversal Media LLC - ineligible per manual audit',
    '22160KAH8': 'Costco Wholesale Corp - ineligible per manual audit',
    '925524BG4': 'Viacom Inc - ineligible per manual audit',
    '037389AW3': 'Aon - ineligible per manual audit',
    '92343VAX2': 'Verizon Communications Inc - ineligible per manual audit',
    '428236BF9': 'HP Inc - ineligible per manual audit',
    '428236BM4': 'HP Inc - ineligible per manual audit',
    '92553PAJ1': 'ViacomCBS - ineligible per manual audit',
    '682134AC5': 'Issuer unverified - ineligible per manual audit',
    '913017BV0': 'Issuer unverified - ineligible per manual audit',
    '30219GAE8': 'Express Scripts - ineligible per manual audit',
    '362333AH9': 'Frontier Florida - ineligible per manual audit',
    '00772BAN1': 'Issuer unverified - ineligible per manual audit',
    '09062XAC7': 'Issuer unverified - ineligible per manual audit',
    '03027XAE0': 'Issuer unverified - ineligible per manual audit',
    '039483BB7': 'Issuer unverified - ineligible per manual audit',
    '534187BB4': 'Issuer unverified - ineligible per manual audit',
    '55907RAA6': 'Issuer unverified - ineligible per manual audit',
    '693506BD8': 'Issuer unverified - ineligible per manual audit',
    '709629AN9': 'Issuer unverified - ineligible per manual audit',
    '219023AF5': 'Issuer unverified - ineligible per manual audit',
    '228227BE3': 'Issuer unverified - ineligible per manual audit',
    '460146CE1': 'Issuer unverified - ineligible per manual audit',
    '00772BAQ4': 'Issuer unverified - ineligible per manual audit',
    '466313AF0': 'Issuer unverified - ineligible per manual audit',
    '902748AA0': 'Issuer unverified - ineligible per manual audit',
    '570535AJ3': 'Markel Corp - ineligible per manual audit',
    '883556AX0': 'Thermo Fisher Scientific Inc - ineligible per manual audit',
    '883556BH4': 'Thermo Fisher Scientific Inc - ineligible per manual audit',
    '959802AL3': 'Western Union Co - ineligible per manual audit',
    '615369AA3': 'Moody''s Corp - ineligible per manual audit',
    '031162BD1': 'Amgen Inc - ineligible per manual audit',
    '03938LAX2': 'ArcelorMittal - ineligible per manual audit',
    '33582VAB4': 'Issuer unverified - ineligible per manual audit',
    '53217VAC3': 'Issuer unverified - ineligible per manual audit',
    '59151KAH1': 'Issuer unverified - ineligible per manual audit',
    '696429AC3': 'Issuer unverified - ineligible per manual audit',
    '219350AU9': 'Issuer unverified - ineligible per manual audit',
    '29250RAS5': 'Issuer unverified - ineligible per manual audit',
    '50540RAR3': 'Laboratory Corp of America Holdings - ineligible per manual audit',
    '574599BG0': 'Issuer unverified - ineligible per manual audit',
    '577081AT9': 'Issuer unverified - ineligible per manual audit',
    '58405UAG7': 'Issuer unverified - ineligible per manual audit',
    '655664AN0': 'Issuer unverified - ineligible per manual audit',
    '91911TAM5': 'Vale Overseas Ltd - ineligible per manual audit',
    '92936MAB3': 'Issuer unverified - ineligible per manual audit',
    '001055AJ1': 'Issuer unverified - ineligible per manual audit',
    '017175AB6': 'Issuer unverified - ineligible per manual audit',
    '029912BE1': 'Issuer unverified - ineligible per manual audit',
    '067901AL2': 'Issuer unverified - ineligible per manual audit',
    '134429AW9': 'Issuer unverified - ineligible per manual audit',
    '87612EAV8': 'Issuer unverified - ineligible per manual audit',
    '459200HA2': 'Issuer unverified - ineligible per manual audit',
    '00817YAT5': 'Aetna Inc - ineligible per manual audit (not callable/DNE)',
    '00817YAU2': 'Aetna Inc - ineligible per manual audit (not callable/DNE)',
    '00817YAW8': 'Aetna Inc - ineligible per manual audit (not callable/DNE)',
    '00817YAX6': 'Aetna Inc - ineligible per manual audit (not callable/DNE)',
    '00817YAY4': 'Aetna Inc - ineligible per manual audit (not callable/DNE)',
    '931427AM0': 'Walgreens Boots Alliance Inc - ineligible per manual audit (not callable/DNE)',
    '931427AP3': 'Walgreens Boots Alliance Inc - ineligible per manual audit (not callable/DNE)',
    '391164AG5': 'Great Plains Energy Inc - ineligible per manual audit (not callable/DNE)',
    '391164AH3': 'Great Plains Energy Inc - ineligible per manual audit (not callable/DNE)',
    '391164AJ9': 'Great Plains Energy Inc - ineligible per manual audit (not callable/DNE)',
    '391164AK6': 'Great Plains Energy Inc - ineligible per manual audit (not callable/DNE)',
    '035242AG1': 'Anheuser-Busch InBev Finance Inc - ineligible per manual audit (not callable/DNE)',
    '747525AM5': 'Qualcomm Inc - ineligible per manual audit (not callable/DNE)',
    '747525AP8': 'Qualcomm Inc - ineligible per manual audit (not callable/DNE)',
    '24713GAD4': 'Delphi Automotive PLC - ineligible per manual audit (not callable/DNE)',
    '694308HR1': 'Pacific Gas & Electric Co - ineligible per manual audit (not callable/DNE)',
    '694308HW0': 'Pacific Gas & Electric Co - ineligible per manual audit (not callable/DNE)',
    '694308HY6': 'Pacific Gas & Electric Co - ineligible per manual audit (not callable/DNE)',
    '20826FAS5': 'ConocoPhillips - ineligible per manual audit (not callable/DNE)',
    '67110KAA9': 'OM Asset Management PLC - ineligible per manual audit (not callable/DNE)',
    '88167AAA9': 'Teva Pharmaceutical Finance III BV - ineligible per manual audit (not callable/DNE)',
    '00206REK4': 'AT&T Inc - ineligible per manual audit (not callable/DNE)',
    '62854AAJ3': 'Mylan NV - ineligible per manual audit (not callable/DNE)',
    '00206REL2': 'AT&T Inc - ineligible per manual audit (not callable/DNE)',
    '00206REM0': 'AT&T Inc - ineligible per manual audit (not callable/DNE)',
    '00206REN8': 'AT&T Inc - ineligible per manual audit (not callable/DNE)',
    '00206REP3': 'AT&T Inc - ineligible per manual audit (not callable/DNE)',
    '00206REQ1': 'AT&T Inc - ineligible per manual audit (not callable/DNE)',
    '067383AE9': 'C R Bard Inc - ineligible per manual audit (not callable/DNE)',
    '71654QBZ4': 'Petroleos Mexicanos - ineligible per manual audit (not callable/DNE)',
    '92343VDG6': 'Verizon Communications Inc - ineligible per manual audit (not callable/DNE)',
    '90131HCD5': '21st Century Fox America Inc - ineligible per manual audit (not callable/DNE)',
    '92343VDF8': 'Verizon Communications Inc - ineligible per manual audit (not callable/DNE)',
    '035240AD2': 'Anheuser-Busch InBev Worldwide Inc - ineligible per manual audit (not callable/DNE)',
    '263534CL1': 'E I du Pont de Nemours and Co - ineligible per manual audit (not callable/DNE)',
    '23355LAB2': 'DXC Technology Co - ineligible per manual audit (not callable/DNE)',
    '694308HP5': 'Pacific Gas & Electric Co - ineligible per manual audit (not callable/bankruptcy)',
    '694308HS9': 'Pacific Gas & Electric Co - ineligible per manual audit (not callable/bankruptcy)',
    '002824BC3': 'Abbott Laboratories - ineligible per manual audit',
    '00206RCX8': 'AT&T Inc - ineligible per manual audit',
    '00206RCY6': 'AT&T Inc - ineligible per manual audit',
    '00206RDA7': 'AT&T Inc - ineligible per manual audit',
    '05526DAR6': 'B A T Capital Corp - ineligible per manual audit',
    '842587CQ8': 'Southern Co - ineligible per manual audit',
    '91911TAN3': 'Vale Overseas Ltd - ineligible per manual audit',
    '20030NCP4': 'Comcast Corp - ineligible per manual audit',
    '695156AS8': 'Packaging Corp of America - ineligible per manual audit',
    '209115AD6': 'Consolidated Edison Inc - ineligible per manual audit',
    '724479AM2': 'Pitney Bowes Inc - ineligible per manual audit',
    '20030NCQ2': 'Comcast Corp - ineligible per manual audit',
    '373334KJ9': 'Georgia Power Co - ineligible per manual audit',
    '459200JF9': 'International Business Machines Corp - ineligible per manual audit',
    '459200JW2': 'International Business Machines Corp - ineligible per manual audit',
    '641423CB2': 'Nevada Power Co - ineligible per manual audit',
    '913017CM9': 'United Technologies Corp - ineligible per manual audit',
    '349553AK3': 'Fortis Inc - ineligible per manual audit (redemption does not explain premature exit)',
    '913017CG2': 'United Technologies Corp - ineligible per manual audit (redemption does not explain premature exit)',
    '913017CQ0': 'United Technologies Corp - ineligible per manual audit (redemption does not explain premature exit)',
    '913017CN7': 'United Technologies Corp - ineligible per manual audit (redemption does not explain premature exit)',
    '263534CE7': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '887317AG0': 'Time Warner Inc - ineligible per manual audit',
    '887317AK1': 'Time Warner Inc - ineligible per manual audit',
    '263534BR9': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '263534BZ1': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '263534CB3': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '263534CC1': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '263534CJ6': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '263534CK3': 'E I du Pont de Nemours and Co - ineligible per manual audit',
    '52107QAF2': 'Issuer unverified - ineligible per manual audit',
    '772739AP3': 'Issuer unverified - ineligible per manual audit',
    '98372PAK4': 'Issuer unverified - ineligible per manual audit',
    '404121AC9': 'HCA Inc - ineligible per manual audit',
    '404121AE5': 'HCA Inc - ineligible per manual audit',
    '92857WAV2': 'Vodafone Group PLC - ineligible per manual audit',
    '31428XAZ9': 'FedEx Corp - ineligible per manual audit',
    '02153LAA2': 'Alterra Finance LLC - ineligible per manual audit',
    '883556AT9': 'Thermo Fisher Scientific Inc - ineligible per manual audit',
    '032511BF3': 'Issuer unverified - ineligible per manual audit',
    '101137AK3': 'Issuer unverified - ineligible per manual audit',
    '219868BX3': 'Corporacion Andina de Fomento - ineligible per manual audit (not callable/DNE)',
    '22303QAL4': 'Covidien - ineligible per manual audit',
    '42217KAS5': 'Issuer unverified - ineligible per manual audit',
    '744448CC3': 'Public Service Co of Colorado - ineligible per manual audit',
    '585055BG0': 'Medtronic Inc - ineligible per manual audit',
    '631103AD0': 'Issuer unverified - ineligible per manual audit',
    '91913YAR1': 'Issuer unverified - ineligible per manual audit',
    '02364WAX3': 'Issuer unverified - ineligible per manual audit',
    '25470DAC3': 'Discovery Communications LLC - ineligible per manual audit',
    '92343VCH5': 'Verizon Communications Inc - ineligible per manual audit',
    '59156RAX6': 'MetLife Inc - ineligible per manual audit',
    '90131HBP9': '21st Century Fox America Inc - ineligible per manual audit',
    '70213BAA9': 'Issuer unverified - ineligible per manual audit',
    '03938LAQ7': 'ArcelorMittal - ineligible per manual audit',
    '20030NBA8': 'Comcast Corp - ineligible per manual audit',
    '50065TAC7': 'Issuer unverified - ineligible per manual audit (DNE)',
    '620076BD0': 'Issuer unverified - ineligible per manual audit',
    '63946BAD2': 'NBCUniversal Media LLC - ineligible per manual audit',
    '00846UAG6': 'Issuer unverified - ineligible per manual audit',
    '04530DAC6': 'Issuer unverified - ineligible per manual audit',
    '33938EAQ0': 'Issuer unverified - ineligible per manual audit',
    '416518AB4': 'Hartford Financial Services Group Inc - ineligible per manual audit',
    '48203RAF1': 'Issuer unverified - ineligible per manual audit',
    '487836BC1': 'Issuer unverified - ineligible per manual audit',
    '713448BN7': 'PepsiCo Inc - ineligible per manual audit',
    '00206RHL9': 'AT&T Inc - ineligible per manual audit',
    '00206RDB5': 'AT&T Inc - ineligible per manual audit',
    '00206RHM7': 'AT&T Inc - ineligible per manual audit',
    '191216BY5': 'Coca-Cola Co - ineligible per manual audit',
    '191216CF5': 'Coca-Cola Co - ineligible per manual audit',
    '92939UAA4': 'WEC Energy Group Inc - ineligible per manual audit',
    '92939UAB2': 'WEC Energy Group Inc - ineligible per manual audit',
    '717081DX8': 'Pfizer Inc - ineligible per manual audit',
    '50077LAR7': 'Kraft Heinz Foods Co - ineligible per manual audit',
    '913017DA4': 'United Technologies Corp - ineligible per manual audit',
    '928563AA3': 'VMware Inc - ineligible per manual audit',
    '723484AG6': 'Pinnacle West Capital Corp - ineligible per manual audit',
    '92343VDW1': 'Verizon Communications Inc - ineligible per manual audit',
    '032654AR6': 'Analog Devices Inc - ineligible per manual audit',
    '205887BZ4': 'Conagra Brands Inc - ineligible per manual audit',
    '377373AE5': 'GlaxoSmithKline Capital PLC - ineligible per manual audit',
    '742718FF1': 'Procter & Gamble Co - ineligible per manual audit',
    '904764AT4': 'Unilever Capital Corp - ineligible per manual audit',
    '023608AG7': 'Ameren Corp - ineligible per manual audit',
    '02361DAL4': 'Issuer unverified - ineligible per manual audit',
    '02361DAM2': 'Issuer unverified - ineligible per manual audit',
    '02361DAN0': 'Issuer unverified - ineligible per manual audit',
    '02361DAP5': 'Issuer unverified - ineligible per manual audit',
    '02361DAQ3': 'Issuer unverified - ineligible per manual audit',
    '12505JAD5': 'CBL & Associates Ltd Partnership - ineligible per manual audit (DNE)',
    '30254WAE9': 'Issuer unverified - ineligible per manual audit (DNE)',
    '676167BQ1': 'Oesterreichische Kontrollbank AG - ineligible per manual audit (DNE)',
    '676167BS7': 'Oesterreichische Kontrollbank AG - ineligible per manual audit (DNE)',
    '65562QBA2': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BC2': 'Issuer unverified - ineligible per manual audit (DNE)',
    '471048AX6': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BA6': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BG3': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BN8': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BS7': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154AW9': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BH1': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BK4': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BT5': 'Issuer unverified - ineligible per manual audit (DNE)',
    '302154BV0': 'Issuer unverified - ineligible per manual audit (DNE)',
    '56585AAZ5': 'Marathon Petroleum Corp - ineligible per manual audit (redemption does not explain premature exit)',
    '023608AF9': 'Ameren Corp - ineligible per manual audit (redemption does not explain premature exit)',
    '25470DBA6': 'Discovery Communications LLC - ineligible per manual audit (redemption does not explain premature exit)',
    '009363AR3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '03073EAG0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '10112RAT1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '151020AK0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '151020AT1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '302570BD7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '421946AG9': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '444859AU6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '444859AY8': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '481165AJ7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '49427RAH5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '494368BD4': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '71644EAH5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '72650RAT9': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '72650RAU6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '74340XAY7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '756109AK0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '81618TAA8': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '832696AD0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '85771PAR3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '85771SAA4': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '884903BB0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '91019PCS9': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '929043AH0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '94973VAR8': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '057224AY3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '20826FAE6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '20826FAJ5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '46623EKD0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '87425EAM5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '929160AR0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '21036PAH1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '23317HAC6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '694308GN1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '002824AU4': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '00434NAB1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '03523TBE7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '101137AM9': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '12626PAJ2': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '224399AS4': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '33766JAD5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '45687AAA0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '45687AAL6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '534187AX7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '56585AAK8': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '581557AX3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '775109AK7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '84755TAE7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '01959EAB4': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '03523TAN8': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '111022AA7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '279158AD1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '500472AF2': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '585055AS5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '628530AX5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '91911TAL7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '302154CQ0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '354613AG6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '361448AP8': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '78409VAH7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '883556BE1': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '03523TAV0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '067383AC3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '125896BC3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '30162AAC2': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '31620MAN6': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '413875AM7': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '502413AZ0': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '577081AZ5': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '629568AT3': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '65473QAR4': 'Issuer unverified - ineligible per manual audit (historical FINRA record unavailable)',
    '65473QAV5': 'NiSource Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '709629AM1': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '91913YAN0': 'Valero Energy Corp - ineligible per manual audit (not selected as confirmed redemption)',
    '92343VBC7': 'Verizon Communications Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '92343VCN2': 'Verizon Communications Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '92857WAS9': 'Vodafone Group PLC - ineligible per manual audit (not selected as confirmed redemption)',
    '06849RAF9': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '40414LAD1': 'HCP Inc / Healthpeak Properties - ineligible per manual audit (not selected as confirmed redemption)',
    '489170AD2': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '502413AY3': 'L3 Technologies Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '724479AH3': 'Pitney Bowes Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '136375BT8': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '59156RAT5': 'MetLife Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '343412AB8': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '454889AN6': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '74348TAN2': 'Prospect Capital Corp - ineligible per manual audit (not selected as confirmed redemption)',
    '776696AC0': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '837004BY5': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '837004CC2': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '887317AF2': 'Time Warner Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '002824AW0': 'Abbott Laboratories - ineligible per manual audit (not selected as confirmed redemption)',
    '002824AZ3': 'Abbott Laboratories - ineligible per manual audit (not selected as confirmed redemption)',
    '120568AT7': 'Bunge Ltd - ineligible per manual audit (not selected as confirmed redemption)',
    '845437BK7': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '884903BG9': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '001055AN2': 'Aflac Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '05541TAF8': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '210518CS3': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '219350AS4': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '277432AH3': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '31428XAR7': 'FedEx Corp - ineligible per manual audit (not selected as confirmed redemption)',
    '92343VCB8': 'Verizon Communications Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '00206RAR3': 'AT&T Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '25746UBL2': 'Dominion Energy Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '260543BX0': 'Dow Chemical Co - ineligible per manual audit (not selected as confirmed redemption)',
    '279158AB5': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '361448AR4': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '44266RAC1': 'Issuer unverified - ineligible per manual audit (not selected as confirmed redemption)',
    '589331AN7': 'Merck & Co Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '98372PAG3': 'XL Capital / XLIT - ineligible per manual audit (not selected as confirmed redemption)',
    '98372PAM0': 'XL Capital / XLIT - ineligible per manual audit (not selected as confirmed redemption)',
    '559080AE6': 'Magellan Midstream Partners LP - ineligible per manual audit (not selected as confirmed redemption)',
    '694308GE1': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GJ0': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GM3': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GQ4': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GS0': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GT8': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GV3': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GW1': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GY7': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308GZ4': 'Pacific Gas & Electric Co - ineligible per manual audit (redemption date not supplied; bankruptcy-period exit)',
    '694308HA8': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HB6': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HC4': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HD2': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HE0': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HF7': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HG5': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HH3': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HK6': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HL4': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HM2': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '694308HN0': 'Pacific Gas & Electric Co - ineligible per manual audit (bankruptcy-period exit)',
    '00751YAA4': 'Advance Auto Parts Inc - ineligible per manual audit (not selected as confirmed redemption)',
    '101137AP2': 'Boston Scientific Corp - ineligible per manual audit (not selected as confirmed redemption)',
}


def excel_date(series):
    """WRDS-exported date cells were stored as Excel serial numbers."""
    numeric = pd.to_numeric(series, errors='coerce')
    from_serial = pd.to_datetime(numeric, unit='D', origin='1899-12-30', errors='coerce')
    from_text = pd.to_datetime(series.where(numeric.isna()), errors='coerce')
    return from_serial.fillna(from_text)


def read_wrds(path):
    wrds = pd.read_csv(path, dtype=str, keep_default_na=False)
    needed = {'COMPLETE_CUSIP', 'CALLABLE', 'MAKE_WHOLE', 'MATURITY'}
    wrds['cusip'] = wrds.COMPLETE_CUSIP.str.strip().str.upper()
    wrds = wrds.loc[wrds.cusip.ne('')].drop_duplicates('cusip').copy()
    for col in ('MATURITY', 'NEXT_CALL_DATE', 'CALL_DATE'):
        if col in wrds:
            wrds[col] = excel_date(wrds[col])
    return wrds.set_index('cusip')


def read_last_bond_observations(path):
    """Read the 40 MB zipped source in chunks; retain only one row per CUSIP."""
    columns = {'cusip', 'DATE', 'MATURITY', 'PRICE_EOM', 'YIELD'}
    path = Path(path)
    if not path.exists() and Path(str(path) + '.zip').exists():
        path = Path(str(path) + '.zip')
    latest = {}
    sample_end = None
    source_rows = 0
    for chunk in pd.read_csv(path, usecols=lambda col: col in columns, dtype=str, chunksize=200_000, encoding='utf-8-sig', low_memory=False):
        if not {'cusip', 'DATE', 'MATURITY'}.issubset(chunk):
            raise ValueError('AGG source requires cusip, DATE, MATURITY')
        source_rows += len(chunk)
        chunk['cusip'] = chunk.cusip.fillna('').str.strip().str.upper()
        chunk['DATE'] = pd.to_datetime(chunk.DATE, errors='coerce')
        chunk['MATURITY'] = pd.to_datetime(chunk.MATURITY, errors='coerce')
        chunk = chunk.loc[chunk.cusip.ne('') & chunk.DATE.notna()]
        if chunk.empty:
            continue
        newest = chunk.DATE.max()
        sample_end = newest if sample_end is None else max(sample_end, newest)
        # Source is not assumed to be in date order.
        last_in_chunk = chunk.sort_values('DATE').drop_duplicates('cusip', keep='last')
        for rec in last_in_chunk.to_dict('records'):
            cusip = rec['cusip']
            if cusip not in latest or rec['DATE'] > latest[cusip]['DATE']:
                latest[cusip] = rec
    return pd.DataFrame(latest.values()), sample_end.to_period('M'), source_rows


def scan(bonds, wrds, sample_end, start, end, all_history=False):
    bonds = bonds.copy()
    # The source maturity takes priority; WRDS can fill any missing source date.
    joined = bonds.join(wrds, on='cusip', how='left', rsuffix='_wrds')
    joined['maturity_for_scan'] = joined.MATURITY.fillna(joined.MATURITY_wrds)
    joined['last_month'] = joined.DATE.dt.to_period('M')
    joined['first_missing_month'] = joined.last_month + 1
    joined['maturity_month'] = joined.maturity_for_scan.dt.to_period('M')
    # Right-censored sample-end rows and scheduled maturities aren't early exits.
    joined = joined.loc[joined.first_missing_month.le(sample_end) & joined.maturity_month.gt(joined.first_missing_month)].copy()
    history_count = len(joined)
    if not all_history:
        joined = joined.loc[joined.last_month.between(start, end)].copy()

    # Already audited; remove from the list of NEW candidates for review.
    reviewed = set(EARLY_REDEMPTIONS) | set(NOT_REDEEMED_EARLY)
    joined = joined.loc[~joined.cusip.isin(reviewed)].copy()

    joined['months_until_maturity'] = (joined.maturity_month.astype('int64') - joined.first_missing_month.astype('int64'))
    joined['tapestry_like'] = (joined.CALLABLE.eq('Y') & joined.MAKE_WHOLE.eq('Y') & joined.NEXT_CALL_DATE.gt(joined.DATE) 
                                & pd.to_numeric(joined.NEXT_CALL_PRICE, errors='coerce').eq(100))
    joined['review_priority'] = '3 - Other premature exit'
    joined.loc[joined.CALLABLE.eq('Y'), 'review_priority'] = '2 - Callable premature exit'
    joined.loc[joined.tapestry_like, 'review_priority'] = '1 - Tapestry-like call terms'
    joined['maturity_match'] = (joined.MATURITY.dt.to_period('M').eq(joined.MATURITY_wrds.dt.to_period('M')))
    joined['maturity_match'] = joined.maturity_match.astype('boolean')
    joined.loc[joined.MATURITY_wrds.isna() | joined.MATURITY.isna(), 'maturity_match'] = pd.NA

    result = pd.DataFrame({
        'review_priority': joined.review_priority,
        'cusip': joined.cusip,
        'issuer': joined.PROSPECTUS_ISSUER_NAME,
        'last_observed_month': joined.last_month.astype(str),
        'first_missing_month': joined.first_missing_month.astype(str),
        'contractual_maturity': joined.maturity_for_scan.dt.strftime('%Y-%m-%d'),
        'months_until_maturity': joined.months_until_maturity,
        'callable': joined.CALLABLE,
        'make_whole': joined.MAKE_WHOLE,
        'next_scheduled_call_date': joined.NEXT_CALL_DATE.dt.strftime('%Y-%m-%d'),
        'next_scheduled_call_price_NOT_actual': joined.NEXT_CALL_PRICE,
        'wrds_maturity_matches': joined.maturity_match,
        'last_recorded_clean_price': joined.get('PRICE_EOM'),
        'last_recorded_yield': joined.get('YIELD'),
        'verification_status': 'POTENTIAL EXIT - NOT VERIFIED',
    })
    result = result.sort_values(['review_priority', 'last_observed_month', 'cusip'], ascending=[True, True, True]).reset_index(drop=True)
    return result, history_count



def main():
    wrds = read_wrds(REFERENCE)
    bonds, sample_end, source_rows = read_last_bond_observations(DEFAULT_BONDS)
    result, all_exits = scan(bonds, wrds, sample_end, pd.Period(START_MONTH, 'M'), pd.Period(END_MONTH, 'M'))

    print('\nEARLY REDEMPTION REVIEW (NOT CONFIRMED REDEMPTIONS)')
    print(f'AGG observations: {source_rows:,} | Unique bonds: {len(bonds):,}')
    print(f'WRDS CUSIPs: {len(wrds):,} | Last source month: {sample_end}')
    print(f'Potential premature exits before prior-review exclusions: {all_exits:,}')
    print(f'Confirmed early redemptions excluded: {len(EARLY_REDEMPTIONS):,}')
    print(f'Other reviewed bonds excluded: {len(NOT_REDEEMED_EARLY):,}')
    print(f'Candidates in review window {START_MONTH} through {END_MONTH}: {len(result):,}')
    if not result.empty:
        print(result.review_priority.value_counts().sort_index().to_string())
        print('\nALL FLAGGED BONDS FOR REVIEW:')
        print(result[['review_priority', 'cusip', 'issuer', 'last_observed_month',
                      'contractual_maturity']].to_string(index=False, max_rows=None))
    else:
        print('No new premature-exit candidates found.')

    print('WARNING: A premature exit can be a redemption OR data/index coverage loss.')
    print('Do not use this report for point-in-time investment eligibility.')


if __name__ == '__main__':
    main()
