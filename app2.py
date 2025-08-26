"""
Ultimate Query-Based Data Aggregator with Extended Input Format

"""

import asyncio
import logging
import json
import os
import re
import time
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Tuple
from datetime import datetime
from enum import Enum
from urllib.parse import quote, urljoin
from concurrent.futures import ThreadPoolExecutor

# Core dependencies
try:
    import aiohttp
    import requests
    from bs4 import BeautifulSoup
    import pandas as pd
    import numpy as np
    from groq import Groq
    
    # Try crawl4ai
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
        CRAWLING_AVAILABLE = True
    except ImportError:
        CRAWLING_AVAILABLE = False
        print("⚠️ crawl4ai not available, using basic HTTP requests")
        
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("Install with: pip install groq beautifulsoup4 requests aiohttp pandas numpy crawl4ai")
    exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataSource(Enum):
    """Comprehensive data sources"""
    # Government & Official
    EIA = "eia"
    IEA = "iea" 
    IRENA = "irena"
    DOE = "doe"
    EPA = "epa"
    NREL = "nrel"
    EUROSTAT = "eurostat"
    UN_STATISTICS = "un_statistics"
    WORLD_BANK = "world_bank"
    OECD = "oecd"
    IMF = "imf"
    
    # Commercial & Market Intelligence
    BLOOMBERG = "bloomberg"
    BLOOMBERGNEF = "bloombergnef"
    REFINITIV = "refinitiv"
    S_AND_P = "s_and_p"
    WOOD_MACKENZIE = "wood_mackenzie"
    RYSTAD_ENERGY = "rystad_energy"
    PLATTS = "platts"
    
    # Research & Academic
    GOOGLE_SCHOLAR = "google_scholar"
    MIT_ENERGY = "mit_energy"
    STANFORD_ENERGY = "stanford_energy"
    NATURE_ENERGY = "nature_energy"
    IEEE_XPLORE = "ieee_xplore"
    
    # Industry Associations
    SOLAR_POWER_EUROPE = "solar_power_europe"
    GWEC = "gwec"
    SEIA = "seia"
    AWEA = "awea"
    IHA = "iha"
    WBA = "wba"
    
    # Specialized Energy Platforms
    EMBER_CLIMATE = "ember_climate"
    OURWORLD_DATA = "ourworld_data"
    GLOBAL_ENERGY_MONITOR = "global_energy_monitor"
    ENERGY_INSTITUTE = "energy_institute"
    
    # Financial & Market Data
    TRADING_ECONOMICS = "trading_economics"
    FRED_ECONOMIC_DATA = "fred"
    YAHOO_FINANCE = "yahoo_finance"
    
    # News & Media
    REUTERS = "reuters"
    FINANCIAL_TIMES = "financial_times"
    BBC_NEWS = "bbc_news"
    
    # Think Tanks & Policy
    BROOKINGS = "brookings"
    CHATHAM_HOUSE = "chatham_house"
    CSIS = "csis"
    
    # Consulting Firms
    MCKINSEY = "mckinsey"
    BCG = "bcg"
    DELOITTE = "deloitte"
    PWC = "pwc"

@dataclass
class EntityInput:
    """Enhanced input entity structure with additional fields"""
    Entity_Name: str
    Entity_Type: str
    Curve_Type: str
    Region: str
    Metric: str
    Metric_Category: str
    Unit: str
    Data_Source_Name: Optional[str] = None
    DataSource_URL: Optional[str] = None
    Is_Disruptor: Optional[bool] = None
    
    def __post_init__(self):
        # Clean inputs
        self.Entity_Name = self.Entity_Name.strip()
        self.Region = self.Region.strip()
        self.Unit = self.Unit.strip()
        
        # Clean optional fields
        if self.Data_Source_Name:
            self.Data_Source_Name = self.Data_Source_Name.strip()
        if self.DataSource_URL:
            self.DataSource_URL = self.DataSource_URL.strip()

@dataclass
class DataPoint:
    """Data point with metadata"""
    year: int
    value: float
    unit: str
    source: str
    url: str
    confidence: float
    data_type: str = "actual"
    extraction_method: str = "unknown"

@dataclass
class SearchResult:
    """Search result from a source"""
    source: str
    url: str
    title: str
    content: str
    data_points: List[DataPoint]
    quality_score: float
    metadata: Dict[str, Any]

class AdvancedLLMService:
    """LLM service for data extraction"""
    
    def __init__(self, api_key: str, model: str = "llama3-70b-8192"):
        if not api_key:
            raise ValueError("Groq API key is required")
        self.client = Groq(api_key=api_key)
        self.model = model
    
    async def extract_entity_data(self, content: str, entity: EntityInput) -> Dict[str, Any]:
        """Extract data for specific entity"""
        
        # Include disruptor context if available
        disruptor_context = ""
        if entity.Is_Disruptor is not None:
            disruptor_status = "disruptive technology" if entity.Is_Disruptor else "established technology"
            disruptor_context = f"Note: {entity.Entity_Name} is considered a {disruptor_status}. "
        
        prompt = f"""
Extract numerical data from this content for: {entity.Entity_Name} in {entity.Region}
Looking for: {entity.Metric} measured in {entity.Unit}
{disruptor_context}

CONTENT:
{content[:4000]}

Extract ALL numerical values with years between 2010-2025. Look for:
- {entity.Metric} data
- Values in {entity.Unit} or convertible units
- Historical and current data
- Any relevant time series

Return JSON:
{{
    "data_points": [
        {{"year": 2024, "value": 123.45, "unit": "{entity.Unit}", "confidence": 0.9, "data_type": "actual"}}
    ],
    "source_quality": "high/medium/low",
    "confidence": 0.85
}}

Return ONLY valid JSON.
"""
        
        try:
            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.05,
                max_tokens=1500
            )
            
            response_text = response.choices[0].message.content.strip()
            return self._parse_json_response(response_text)
            
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return {"data_points": [], "confidence": 0.0}
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON response with fallback"""
        try:
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                json_text = response[start:end].strip()
            else:
                start = response.find('{')
                if start != -1:
                    brace_count = 0
                    end = start
                    for i, char in enumerate(response[start:], start):
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end = i
                                break
                    json_text = response[start:end+1]
                else:
                    json_text = response
            
            return json.loads(json_text)
        except Exception:
            return {"data_points": [], "confidence": 0.0}

class ComprehensiveDataExtractor:
    """Data extraction using regex patterns"""
    
    @staticmethod
    def extract_numerical_data(text: str, entity: EntityInput) -> List[Dict[str, Any]]:
        """Extract numerical data using patterns"""
        
        data_points = []
        
        # Build unit patterns
        base_unit = entity.Unit.lower()
        unit_patterns = [base_unit]
        
        # Add common variations
        if base_unit in ['gwh', 'mwh', 'kwh', 'twh']:
            unit_patterns.extend(['gwh', 'mwh', 'kwh', 'twh'])
        elif base_unit in ['gw', 'mw', 'kw', 'tw']:
            unit_patterns.extend(['gw', 'mw', 'kw', 'tw'])
        elif 'usd' in base_unit or '$' in base_unit:
            unit_patterns.extend(['usd', 'dollar', 'billion', 'million', '$'])
        
        unit_pattern = '|'.join(unit_patterns)
        
        # Comprehensive regex patterns
        patterns = [
            # Year: value unit
            rf'(\d{{4}})[:\s\-–,]+[\$€£¥]?([\d,]+(?:\.\d+)?)\s*({unit_pattern}|billion|million)',
            
            # In year, value was X unit
            rf'in\s+(\d{{4}})[,\s]+(?:was|were|reached|totaled)?\s*[\$€£¥]?([\d,]+(?:\.\d+)?)\s*({unit_pattern}|billion|million)',
            
            # value unit in year
            rf'[\$€£¥]?([\d,]+(?:\.\d+)?)\s*({unit_pattern}|billion|million)\s+in\s+(\d{{4}})',
            
            # Table format: Year | Value
            rf'(\d{{4}})\s*[\|\s]\s*([\d,]+(?:\.\d+)?)\s*({unit_pattern}|billion|million)?',
            
            # Entity specific: Solar capacity was X GW in year
            rf'{re.escape(entity.Entity_Name.lower())}.*?(\d{{4}}).*?([\d,]+(?:\.\d+)?)\s*({unit_pattern})',
            
            # Region specific: USA had X GW in year
            rf'{re.escape(entity.Region.lower())}.*?(\d{{4}}).*?([\d,]+(?:\.\d+)?)\s*({unit_pattern})',
        ]
        
        for pattern in patterns:
            try:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                for match in matches:
                    try:
                        year = None
                        value = None
                        unit = entity.Unit
                        data_type = "actual"
                        
                        # Parse match groups flexibly
                        for item in match:
                            if item.isdigit() and len(item) == 4:
                                year_candidate = int(item)
                                if 2010 <= year_candidate <= 2025:
                                    year = year_candidate
                                    if year > 2024:
                                        data_type = "forecast"
                            elif re.match(r'^[\d,]+(?:\.\d+)?$', item):
                                value = float(item.replace(',', ''))
                            elif item and not item.isdigit() and item.lower() in ['billion', 'million']:
                                # Handle scaling
                                if item.lower() == 'billion':
                                    value = value * 1000 if value else None  # Convert to millions
                                unit = entity.Unit
                        
                        if year and value and value > 0:
                            data_points.append({
                                'year': year,
                                'value': value,
                                'unit': unit,
                                'data_type': data_type,
                                'confidence': 0.7,
                                'extraction_method': 'regex'
                            })
                            
                    except (ValueError, IndexError):
                        continue
                        
            except Exception as e:
                logger.debug(f"Pattern {pattern} failed: {e}")
                continue
        
        return ComprehensiveDataExtractor._deduplicate_data_points(data_points)
    
    @staticmethod
    def _deduplicate_data_points(data_points: List[Dict]) -> List[Dict]:
        """Remove duplicates and resolve conflicts"""
        if not data_points:
            return []
        
        # Group by year
        year_groups = {}
        for point in data_points:
            year = point.get('year')
            if year:
                if year not in year_groups:
                    year_groups[year] = []
                year_groups[year].append(point)
        
        # Resolve conflicts
        resolved_points = []
        for year, points in year_groups.items():
            if len(points) == 1:
                resolved_points.append(points[0])
            else:
                # Use median for multiple values
                values = [p['value'] for p in points if isinstance(p.get('value'), (int, float))]
                if values:
                    # Remove outliers
                    if len(values) > 2:
                        q1 = np.percentile(values, 25)
                        q3 = np.percentile(values, 75)
                        iqr = q3 - q1
                        lower = q1 - 1.5 * iqr
                        upper = q3 + 1.5 * iqr
                        values = [v for v in values if lower <= v <= upper]
                    
                    if values:
                        best_point = max(points, key=lambda p: p.get('confidence', 0))
                        best_point.update({
                            'value': np.median(values),
                            'confidence': min(best_point.get('confidence', 0) + 0.1, 1.0)
                        })
                        resolved_points.append(best_point)
        
        return sorted(resolved_points, key=lambda x: x.get('year', 0))

class UniversalSourceSearcher:
    """Universal searcher for all data sources with priority for specified sources"""
    
    def __init__(self, llm_service: AdvancedLLMService):
        self.llm_service = llm_service
        self.extractor = ComprehensiveDataExtractor()
        self.source_configs = self._initialize_source_configs()
    
    def _initialize_source_configs(self) -> Dict[DataSource, Dict[str, Any]]:
        """Initialize source configurations"""
        return {
            DataSource.EIA: {
                "base_url": "https://www.eia.gov",
                "search_urls": [
                    "https://www.eia.gov/search/?q={query}",
                    "https://www.eia.gov/electricity/data/?q={query}",
                ],
                "authority": 0.98,
                "rate_limit": 1.0
            },
            DataSource.IEA: {
                "base_url": "https://www.iea.org",
                "search_urls": [
                    "https://www.iea.org/search?q={query}",
                    "https://www.iea.org/data-and-statistics?q={query}",
                ],
                "authority": 0.97,
                "rate_limit": 1.5
            },
            DataSource.IRENA: {
                "base_url": "https://www.irena.org",
                "search_urls": [
                    "https://www.irena.org/search?searchtext={query}",
                    "https://www.irena.org/Data",
                ],
                "authority": 0.96,
                "rate_limit": 2.0
            },
            DataSource.BLOOMBERGNEF: {
                "base_url": "https://about.bnef.com",
                "search_urls": [
                    "https://about.bnef.com/?s={query}",
                    "https://about.bnef.com/blog/?s={query}",
                ],
                "authority": 0.92,
                "rate_limit": 3.0
            },
            DataSource.WORLD_BANK: {
                "base_url": "https://data.worldbank.org",
                "search_urls": [
                    "https://data.worldbank.org/search?q={query}",
                ],
                "authority": 0.95,
                "rate_limit": 2.0
            },
            DataSource.EMBER_CLIMATE: {
                "base_url": "https://ember-climate.org",
                "search_urls": [
                    "https://ember-climate.org/?s={query}",
                    "https://ember-climate.org/data/",
                ],
                "authority": 0.88,
                "rate_limit": 2.0
            },
            DataSource.OURWORLD_DATA: {
                "base_url": "https://ourworldindata.org",
                "search_urls": [
                    "https://ourworldindata.org/search?q={query}",
                ],
                "authority": 0.87,
                "rate_limit": 2.0
            },
            DataSource.GOOGLE_SCHOLAR: {
                "base_url": "https://scholar.google.com",
                "search_urls": [
                    "https://scholar.google.com/scholar?q={query}",
                ],
                "authority": 0.85,
                "rate_limit": 4.0
            },
            DataSource.SEIA: {
                "base_url": "https://www.seia.org",
                "search_urls": [
                    "https://www.seia.org/?s={query}",
                ],
                "authority": 0.83,
                "rate_limit": 2.5
            },
            DataSource.AWEA: {
                "base_url": "https://www.awea.org",
                "search_urls": [
                    "https://www.awea.org/?s={query}",
                ],
                "authority": 0.82,
                "rate_limit": 2.5
            },
        }
    
    async def search_for_entity(self, entity: EntityInput) -> List[SearchResult]:
        """Search for specific entity data with priority for specified source"""
        
        # Generate search queries
        search_queries = self._generate_search_queries(entity)
        
        # Determine relevant sources with priority for specified source
        relevant_sources = self._get_relevant_sources(entity)
        
        logger.info(f"🔍 Searching for {entity.Entity_Name} in {entity.Region}")
        logger.info(f"📊 Target: {entity.Metric} ({entity.Unit})")
        if entity.Data_Source_Name:
            logger.info(f"🎯 Priority Source: {entity.Data_Source_Name}")
        
        all_results = []
        
        # If specific DataSource_URL provided, try it first
        if entity.DataSource_URL:
            try:
                logger.info(f"🔗 Trying provided URL: {entity.DataSource_URL}")
                content = await self._fetch_content(entity.DataSource_URL)
                if content:
                    result = await self._process_content(
                        content, entity.DataSource_URL, 
                        entity.Data_Source_Name or "provided_source", entity
                    )
                    if result:
                        result.metadata['is_priority_source'] = True
                        all_results.append(result)
            except Exception as e:
                logger.warning(f"Failed to fetch from provided URL: {e}")
        
        # Execute searches with concurrency control
        semaphore = asyncio.Semaphore(5)
        tasks = []
        
        for source in relevant_sources[:15]:  # Limit to top 15 sources
            for query in search_queries[:3]:  # Top 3 queries
                task = self._search_single_source(source, query, entity, semaphore)
                tasks.append(task)
        
        # Collect results
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, list):
                all_results.extend(result)
            elif isinstance(result, Exception):
                logger.debug(f"Search task failed: {result}")
        
        # Sort by quality with priority source boost
        for result in all_results:
            if result.metadata.get('is_priority_source'):
                result.quality_score *= 1.2  # Boost priority source
        
        all_results.sort(key=lambda x: x.quality_score, reverse=True)
        
        logger.info(f"✅ Found {len(all_results)} results for {entity.Entity_Name}")
        return all_results[:20]  # Return top 20 results
    
    def _generate_search_queries(self, entity: EntityInput) -> List[str]:
        """Generate search queries for entity"""
        queries = []
        
        # Primary query
        queries.append(f"{entity.Entity_Name} {entity.Region} {entity.Metric} {entity.Unit}")
        
        # Add disruptor-specific queries if applicable
        if entity.Is_Disruptor:
            queries.append(f"disruptive {entity.Entity_Name} {entity.Region} adoption")
            queries.append(f"{entity.Entity_Name} disruption {entity.Region} market")
        
        return queries[:10]
    
    def _get_relevant_sources(self, entity: EntityInput) -> List[DataSource]:
        """Get relevant sources for entity with priority handling"""
        
        high_priority = []
        medium_priority = []
        
        # If specific data source name provided, prioritize matching sources
        if entity.Data_Source_Name:
            source_name_lower = entity.Data_Source_Name.lower()
            if 'bloomberg' in source_name_lower or 'bnef' in source_name_lower:
                high_priority.insert(0, DataSource.BLOOMBERGNEF)
                high_priority.insert(0, DataSource.BLOOMBERG)
            elif 'eia' in source_name_lower:
                high_priority.insert(0, DataSource.EIA)
            elif 'iea' in source_name_lower:
                high_priority.insert(0, DataSource.IEA)
            elif 'irena' in source_name_lower:
                high_priority.insert(0, DataSource.IRENA)
            elif 'world bank' in source_name_lower:
                high_priority.insert(0, DataSource.WORLD_BANK)
        
        # Always include key government sources
        high_priority.extend([DataSource.EIA, DataSource.IEA, DataSource.IRENA])
        
        # Regional prioritization
        region_lower = entity.Region.lower()
        if 'us' in region_lower or 'america' in region_lower or 'usa' in region_lower:
            if DataSource.EIA not in high_priority:
                high_priority.insert(0, DataSource.EIA)
            high_priority.append(DataSource.SEIA)
        elif 'europe' in region_lower:
            high_priority.append(DataSource.EUROSTAT)
        elif 'global' in region_lower or 'world' in region_lower:
            high_priority.extend([DataSource.WORLD_BANK, DataSource.OURWORLD_DATA])
        
        # Technology-specific sources
        entity_lower = entity.Entity_Name.lower()
        if 'solar' in entity_lower or 'pv' in entity_lower:
            high_priority.extend([DataSource.IRENA, DataSource.SEIA])
            medium_priority.append(DataSource.SOLAR_POWER_EUROPE)
        elif 'wind' in entity_lower:
            high_priority.extend([DataSource.GWEC, DataSource.AWEA])
        
        # Commercial sources for market data or disruptive technologies
        if ('market' in entity.Metric.lower() or 'investment' in entity.Metric.lower() 
            or entity.Is_Disruptor):
            if DataSource.BLOOMBERGNEF not in high_priority:
                high_priority.extend([DataSource.BLOOMBERGNEF, DataSource.BLOOMBERG])
        
        # Add specialized platforms
        medium_priority.extend([
            DataSource.EMBER_CLIMATE, DataSource.OURWORLD_DATA, 
            DataSource.GOOGLE_SCHOLAR
        ])
        
        # Add remaining sources
        all_sources = list(DataSource)
        low_priority = [s for s in all_sources if s not in high_priority and s not in medium_priority]
        
        return high_priority + medium_priority + low_priority
    
    async def _search_single_source(self, source: DataSource, query: str,
                                   entity: EntityInput, semaphore) -> List[SearchResult]:
        """Search a single source"""
        
        async with semaphore:
            try:
                config = self.source_configs.get(source, {})
                if not config:
                    return []
                
                results = []
                
                for search_url_template in config.get('search_urls', []):
                    try:
                        search_url = search_url_template.format(query=quote(query))
                        
                        # Fetch content
                        content = await self._fetch_content(search_url)
                        if not content:
                            continue
                        
                        # Process content
                        result = await self._process_content(content, search_url, source, entity)
                        if result:
                            results.append(result)
                        
                        # Rate limiting
                        await asyncio.sleep(config.get('rate_limit', 2.0))
                        
                    except Exception as e:
                        logger.debug(f"Search failed for {source.value}: {e}")
                        continue
                
                return results
                
            except Exception as e:
                logger.error(f"Source search failed for {source.value}: {e}")
                return []
    
    async def _fetch_content(self, url: str) -> Optional[str]:
        """Fetch content from URL"""
        
        if CRAWLING_AVAILABLE:
            try:
                async with AsyncWebCrawler(verbose=False) as crawler:
                    result = await crawler.arun(
                        url=url,
                        word_count_threshold=100,
                        extraction_strategy="NoExtractionStrategy"
                    )
                    if result.success:
                        return getattr(result, 'text', '') or getattr(result, 'markdown', '')
            except Exception as e:
                logger.debug(f"Crawler failed for {url}: {e}")
        
        # Fallback to basic HTTP
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                async with session.get(url, headers=headers) as response:
                    if response.status == 200:
                        html = await response.text()
                        soup = BeautifulSoup(html, 'html.parser')
                        
                        # Remove unwanted elements
                        for element in soup(["script", "style", "nav", "footer", "header"]):
                            element.decompose()
                        
                        return soup.get_text()
        except Exception as e:
            logger.debug(f"HTTP fetch failed for {url}: {e}")
        
        return None
    
    async def _process_content(self, content: str, url: str, source: Union[DataSource, str],
                              entity: EntityInput) -> Optional[SearchResult]:
        """Process content and extract data"""
        
        try:
            # Extract data using LLM
            llm_data = await self.llm_service.extract_entity_data(content, entity)
            
            # Extract data using regex
            regex_data = self.extractor.extract_numerical_data(content, entity)
            
            # Combine data points
            all_data_points = []
            
            source_name = source.value if isinstance(source, DataSource) else str(source)
            
            # Process LLM data
            for point in llm_data.get('data_points', []):
                if point.get('year') and point.get('value'):
                    dp = DataPoint(
                        year=point['year'],
                        value=point['value'],
                        unit=point.get('unit', entity.Unit),
                        source=source_name,
                        url=url,
                        confidence=point.get('confidence', 0.7),
                        data_type=point.get('data_type', 'actual'),
                        extraction_method='llm'
                    )
                    all_data_points.append(dp)
            
            # Process regex data
            for point in regex_data:
                if point.get('year') and point.get('value'):
                    dp = DataPoint(
                        year=point['year'],
                        value=point['value'],
                        unit=point.get('unit', entity.Unit),
                        source=source_name,
                        url=url,
                        confidence=point.get('confidence', 0.6),
                        data_type=point.get('data_type', 'actual'),
                        extraction_method='regex'
                    )
                    all_data_points.append(dp)
            
            # Calculate quality score
            quality_score = self._calculate_quality_score(all_data_points, content, source, entity)
            
            if quality_score < 0.1:  # Skip very low quality results
                return None
            
            return SearchResult(
                source=source_name,
                url=url,
                title=self._extract_title(content, entity),
                content=content[:1000],
                data_points=all_data_points,
                quality_score=quality_score,
                metadata={
                    'authority': self.source_configs.get(source, {}).get('authority', 0.5) if isinstance(source, DataSource) else 0.7,
                    'content_length': len(content),
                    'llm_confidence': llm_data.get('confidence', 0),
                    'data_points_found': len(all_data_points),
                    'is_priority_source': source_name == entity.Data_Source_Name
                }
            )
            
        except Exception as e:
            logger.error(f"Content processing failed: {e}")
            return None
    
    def _calculate_quality_score(self, data_points: List[DataPoint], content: str, 
                                source: Union[DataSource, str], entity: EntityInput) -> float:
        """Calculate quality score"""
        score = 0.0
        
        # Base authority score
        if isinstance(source, DataSource):
            config = self.source_configs.get(source, {})
            score += config.get('authority', 0.5) * 0.3
        else:
            # For custom sources, use medium authority
            score += 0.7 * 0.3
        
        # Data availability
        if data_points:
            score += min(len(data_points) * 0.1, 0.4)
            
            # Data quality indicators
            avg_confidence = sum(dp.confidence for dp in data_points) / len(data_points)
            score += avg_confidence * 0.2
        
        # Content relevance
        content_lower = content.lower()
        entity_terms = entity.Entity_Name.lower().split()
        region_terms = entity.Region.lower().split()
        
        # Entity relevance
        entity_matches = sum(1 for term in entity_terms if term in content_lower)
        score += min(entity_matches / len(entity_terms), 1.0) * 0.1
        
        # Region relevance
        if any(term in content_lower for term in region_terms):
            score += 0.1
        
        # Unit relevance
        if entity.Unit.lower() in content_lower:
            score += 0.05
        
        return min(score, 1.0)
    
    def _extract_title(self, content: str, entity: EntityInput) -> str:
        """Extract meaningful title"""
        lines = content.split('\n')
        for line in lines[:10]:
            line = line.strip()
            if line and len(line) > 10 and len(line) < 200:
                if any(term in line.lower() for term in entity.Entity_Name.lower().split()):
                    return line
        return f"{entity.Entity_Name} Data - {entity.Region}"

class EntityDataAggregator:
    """Main aggregator for entity data processing"""
    
    def __init__(self, groq_api_key: str):
        self.llm_service = AdvancedLLMService(groq_api_key)
        self.searcher = UniversalSourceSearcher(self.llm_service)
    
    async def process_entities(self, input_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process list of entities and return structured output"""
        
        logger.info(f"Processing {len(input_data)} entities")
        
        output_data = []
        
        for i, entity_dict in enumerate(input_data):
            try:
                # Create entity object
                entity = EntityInput(**entity_dict)
                
                logger.info(f"Processing {i+1}/{len(input_data)}: {entity.Entity_Name}")
                
                # Search for entity data
                search_results = await self.searcher.search_for_entity(entity)
                
                # Process and format results
                formatted_result = self._format_entity_output(entity, search_results)
                output_data.append(formatted_result)
                
                logger.info(f"Completed {entity.Entity_Name}: {len(formatted_result['Y'])} data points")
                
            except Exception as e:
                logger.error(f"Failed to process {entity_dict.get('Entity_Name', 'Unknown')}: {e}")
                # Add error entry
                output_data.append(self._create_error_output(entity_dict, str(e)))
        
        logger.info(f"Processing completed: {len(output_data)} results")
        return output_data
    
    def _format_entity_output(self, entity: EntityInput, search_results: List[SearchResult]) -> Dict[str, Any]:
        """Format entity results into required output format"""
        
        # Collect all data points
        all_data_points = []
        all_urls = set()
        
        for result in search_results:
            all_urls.add(result.url)
            all_data_points.extend(result.data_points)
        
        # Add the original DataSource_URL if provided
        if entity.DataSource_URL:
            all_urls.add(entity.DataSource_URL)
        
        # Consolidate data points by year
        consolidated_data = self._consolidate_data_points(all_data_points)
        
        # Create X (years) and Y (values) arrays for 2010-2025
        years_range = list(range(2010, 2026))  # 2010-2025
        values_array = []
        
        # Create mapping of year to value
        year_value_map = {dp['year']: dp['value'] for dp in consolidated_data}
        
        # Fill values array - None for missing years, actual values for found years
        for year in years_range:
            if year in year_value_map:
                values_array.append(year_value_map[year])
            else:
                values_array.append(None)  # Leave gaps as None
        
        # Calculate quality score
        quality_score = self._calculate_entity_quality_score(search_results, consolidated_data)
        
        # Format output according to specification
        return {
            "Entity_Name": entity.Entity_Name,
            "Entity_Type": entity.Entity_Type,
            "Curve_Type": entity.Curve_Type,
            "Region": entity.Region,
            "Metric": entity.Metric,
            "Metric_Category": entity.Metric_Category,
            "Unit": entity.Unit,
            "Data_Source_Name": entity.Data_Source_Name,
            "DataSource_URL": entity.DataSource_URL,
            "Is_Disruptor": entity.Is_Disruptor,
            "DataSource_URLs": list(all_urls)[:10],  # Top 10 URLs
            "Quality_Score": round(quality_score, 3) if quality_score > 0 else None,
            "X": years_range,  # Always 2010-2025
            "Y": values_array  # Values with None for missing years
        }
    
    def _consolidate_data_points(self, all_data_points: List[DataPoint]) -> List[Dict[str, Any]]:
        """Consolidate data points by year with conflict resolution"""
        
        if not all_data_points:
            return []
        
        # Filter data points to 2010-2025 range
        valid_points = [dp for dp in all_data_points if 2010 <= dp.year <= 2025]
        
        if not valid_points:
            return []
        
        # Group by year
        year_groups = {}
        for dp in valid_points:
            if dp.year not in year_groups:
                year_groups[dp.year] = []
            year_groups[dp.year].append(dp)
        
        # Resolve conflicts for each year
        consolidated = []
        for year in sorted(year_groups.keys()):
            points = year_groups[year]
            
            if len(points) == 1:
                dp = points[0]
                consolidated.append({
                    'year': dp.year,
                    'value': dp.value,
                    'unit': dp.unit,
                    'confidence': dp.confidence,
                    'source': dp.source
                })
            else:
                # Multiple sources - intelligent consolidation
                resolved = self._resolve_data_conflicts(points, year)
                if resolved:
                    consolidated.append(resolved)
        
        return consolidated
    
    def _resolve_data_conflicts(self, points: List[DataPoint], year: int) -> Optional[Dict[str, Any]]:
        """Resolve conflicts between multiple data points for same year"""
        
        # Extract valid values
        valid_points = [p for p in points if p.value and p.value > 0]
        if not valid_points:
            return None
        
        values = [p.value for p in valid_points]
        confidences = [p.confidence for p in valid_points]
        sources = [p.source for p in valid_points]
        
        # Statistical validation - remove outliers if we have enough data
        if len(values) > 2:
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
            
            if iqr > 0:  # Only remove outliers if there's variation
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                filtered_data = [
                    (v, c, s, p) for v, c, s, p in zip(values, confidences, sources, valid_points)
                    if lower_bound <= v <= upper_bound
                ]
                
                if filtered_data:
                    values, confidences, sources, valid_points = zip(*filtered_data)
                    values = list(values)
                    confidences = list(confidences)
                    sources = list(sources)
        
        # Weighted average based on confidence
        if confidences and sum(confidences) > 0:
            final_value = np.average(values, weights=confidences)
        else:
            final_value = np.median(values)
        
        avg_confidence = np.mean(confidences) if confidences else 0.5
        
        # Calculate agreement score
        cv = np.std(values) / np.mean(values) if np.mean(values) > 0 else 1.0
        agreement_score = max(0.1, 1.0 - cv)
        
        best_point = max(valid_points, key=lambda p: p.confidence)
        
        return {
            'year': year,
            'value': round(final_value, 2),
            'unit': best_point.unit,
            'confidence': avg_confidence * agreement_score,
            'source': f"consolidated_{len(valid_points)}_sources",
            'agreement_score': agreement_score,
            'source_count': len(valid_points)
        }
    
    def _calculate_entity_quality_score(self, search_results: List[SearchResult], 
                                       consolidated_data: List[Dict]) -> float:
        """Calculate overall quality score for entity"""
        
        if not search_results:
            return 0.0
        
        # Average quality of search results
        avg_result_quality = sum(r.quality_score for r in search_results) / len(search_results)
        
        # Data availability factor
        data_points_found = len(consolidated_data)
        data_factor = min(data_points_found / 16.0, 0.3)  # Up to 0.3 for 16 years of data
        
        # Source diversity factor
        unique_sources = len(set(r.source for r in search_results))
        source_factor = min(unique_sources / 5.0, 0.2)  # Up to 0.2 for 5+ sources
        
        # Time coverage factor
        if consolidated_data:
            years_covered = len(consolidated_data)
            time_factor = min(years_covered / 16.0, 0.2)  # Up to 0.2 for full coverage
        else:
            time_factor = 0.0
        
        # High authority source bonus
        authority_scores = [r.metadata.get('authority', 0.5) for r in search_results]
        if authority_scores:
            authority_bonus = max(authority_scores) * 0.1
        else:
            authority_bonus = 0.0
        
        total_score = avg_result_quality * 0.3 + data_factor + source_factor + time_factor + authority_bonus
        
        return min(total_score, 1.0)
    
    def _create_error_output(self, entity_dict: Dict[str, Any], error: str) -> Dict[str, Any]:
        """Create error output entry"""
        return {
            "Entity_Name": entity_dict.get('Entity_Name', 'Unknown'),
            "Entity_Type": entity_dict.get('Entity_Type', 'Unknown'),
            "Curve_Type": entity_dict.get('Curve_Type', 'Unknown'),
            "Region": entity_dict.get('Region', 'Unknown'),
            "Metric": entity_dict.get('Metric', 'Unknown'),
            "Metric_Category": entity_dict.get('Metric_Category', 'Unknown'),
            "Unit": entity_dict.get('Unit', 'Unknown'),
            "Data_Source_Name": entity_dict.get('Data_Source_Name'),
            "DataSource_URL": entity_dict.get('DataSource_URL'),
            "Is_Disruptor": entity_dict.get('Is_Disruptor'),
            "DataSource_URLs": [],
            "Quality_Score": None,
            "X": list(range(2010, 2026)),
            "Y": [None] * 16,  # All None values for 2010-2025
            "Error": error
        }

# Main functions for external use

async def process_entity_list(input_data: List[Dict[str, Any]], groq_api_key: str, 
                             max_concurrent: int = 3) -> List[Dict[str, Any]]:
    """
    Main function to process entity list with enhanced input format
    
    Args:
        input_data: List of entity dictionaries with required and optional fields
        groq_api_key: Groq API key for LLM processing
        max_concurrent: Maximum concurrent processing
    
    Returns:
        List of formatted results with X/Y arrays and additional metadata
    """
    
    # Validate inputs
    for i, entity in enumerate(input_data):
        required_fields = ['Entity_Name', 'Entity_Type', 'Curve_Type', 'Region', 'Metric', 'Metric_Category', 'Unit']
        missing_fields = [field for field in required_fields if field not in entity or not entity[field]]
        
        if missing_fields:
            raise ValueError(f"Entity {i}: Missing required fields: {missing_fields}")
    
    # Create aggregator
    aggregator = EntityDataAggregator(groq_api_key)
    
    # Process with concurrency control
    if max_concurrent > 1:
        return await _process_entities_concurrent(aggregator, input_data, max_concurrent)
    else:
        return await aggregator.process_entities(input_data)

async def _process_entities_concurrent(aggregator: EntityDataAggregator, 
                                     input_data: List[Dict[str, Any]], 
                                     max_concurrent: int) -> List[Dict[str, Any]]:
    """Process entities with concurrency control"""
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def process_single_entity(entity_dict: Dict[str, Any]) -> Dict[str, Any]:
        async with semaphore:
            try:
                entity = EntityInput(**entity_dict)
                search_results = await aggregator.searcher.search_for_entity(entity)
                return aggregator._format_entity_output(entity, search_results)
            except Exception as e:
                logger.error(f"Failed to process {entity_dict.get('Entity_Name')}: {e}")
                return aggregator._create_error_output(entity_dict, str(e))
    
    # Process all entities
    tasks = [process_single_entity(entity) for entity in input_data]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle any exceptions
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Entity {i} processing failed: {result}")
            processed_results.append(aggregator._create_error_output(input_data[i], str(result)))
        else:
            processed_results.append(result)
    
    return processed_results

def validate_input_data(input_data: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """
    Validate input data format with enhanced field support
    
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    required_fields = ['Entity_Name', 'Entity_Type', 'Curve_Type', 'Region', 'Metric', 'Metric_Category', 'Unit']
    optional_fields = ['Data_Source_Name', 'DataSource_URL', 'Is_Disruptor']
    errors = []
    
    if not isinstance(input_data, list):
        errors.append("Input data must be a list")
        return False, errors
    
    for i, entity in enumerate(input_data):
        if not isinstance(entity, dict):
            errors.append(f"Entity {i}: Must be a dictionary")
            continue
        
        # Check required fields
        for field in required_fields:
            if field not in entity:
                errors.append(f"Entity {i}: Missing required field '{field}'")
            elif not entity[field] or str(entity[field]).strip() == '':
                errors.append(f"Entity {i}: Empty value for required field '{field}'")
        
        # Validate optional fields if present
        if 'Is_Disruptor' in entity and entity['Is_Disruptor'] is not None:
            if not isinstance(entity['Is_Disruptor'], bool):
                errors.append(f"Entity {i}: 'Is_Disruptor' must be a boolean (true/false)")
        
        if 'DataSource_URL' in entity and entity['DataSource_URL']:
            url = str(entity['DataSource_URL']).strip()
            if not (url.startswith('http://') or url.startswith('https://')):
                errors.append(f"Entity {i}: 'DataSource_URL' must be a valid URL starting with http:// or https://")
    
    return len(errors) == 0, errors

def export_results_to_formats(output_data: List[Dict[str, Any]], 
                             base_filename: str = "entity_results") -> Dict[str, str]:
    """Export results to multiple formats with enhanced metadata"""
    
    export_info = {}
    
    # JSON Export
    json_filename = f"{base_filename}.json"
    with open(json_filename, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_entities': len(output_data),
            'data_format': 'X: years 2010-2025, Y: values with None for missing data',
            'enhanced_fields': ['Data_Source_Name', 'DataSource_URL', 'Is_Disruptor'],
            'results': output_data
        }, f, indent=2, default=str)
    export_info['json'] = json_filename
    
    # CSV Export (flattened time series)
    csv_data = []
    for result in output_data:
        base_info = {
            'Entity_Name': result.get('Entity_Name'),
            'Entity_Type': result.get('Entity_Type'),
            'Region': result.get('Region'),
            'Metric': result.get('Metric'),
            'Unit': result.get('Unit'),
            'Data_Source_Name': result.get('Data_Source_Name'),
            'DataSource_URL': result.get('DataSource_URL'),
            'Is_Disruptor': result.get('Is_Disruptor'),
            'Quality_Score': result.get('Quality_Score'),
            'Total_URLs': len(result.get('DataSource_URLs', []))
        }
        
        # Add time series data
        X_data = result.get('X', [])
        Y_data = result.get('Y', [])
        
        if X_data and Y_data:
            for year, value in zip(X_data, Y_data):
                row = base_info.copy()
                row.update({
                    'Year': year,
                    'Value': value,
                    'Has_Data': value is not None
                })
                csv_data.append(row)
        else:
            csv_data.append(base_info)
    
    csv_filename = f"{base_filename}.csv"
    if csv_data:
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_filename, index=False)
        export_info['csv'] = csv_filename
    
    return export_info

# Demo and Testing

class EntityDemo:
    """Demo class for testing entity processing with enhanced format"""
    
    def __init__(self, groq_api_key: str):
        self.aggregator = EntityDataAggregator(groq_api_key)
    
    def get_sample_input_data(self) -> List[Dict[str, Any]]:
        """Get sample input data for testing with enhanced format"""
        return [
            {
                "Entity_Name": "Solar PV",
                "Entity_Type": "Technology",
                "Curve_Type": "Adoption",
                "Region": "USA",
                "Metric": "Annual Power Generation",
                "Metric_Category": "Annual Adoption",
                "Unit": "GWh",
                "Data_Source_Name": "BloombergNEF",
                "DataSource_URL": "https://about.bnef.com/blog/",
                "Is_Disruptor": True
            },
            {
                "Entity_Name": "Wind Energy",
                "Entity_Type": "Technology", 
                "Curve_Type": "Adoption",
                "Region": "China",
                "Metric": "Installed Capacity",
                "Metric_Category": "Cumulative Adoption",
                "Unit": "GW",
                "Data_Source_Name": "IEA",
                "DataSource_URL": "https://www.iea.org/data-and-statistics",
                "Is_Disruptor": True
            },
            {
                "Entity_Name": "Electric Vehicles",
                "Entity_Type": "Technology",
                "Curve_Type": "Adoption", 
                "Region": "Global",
                "Metric": "Annual Sales",
                "Metric_Category": "Annual Adoption",
                "Unit": "Million Units",
                "Data_Source_Name": "Bloomberg",
                "DataSource_URL": None,
                "Is_Disruptor": True
            }
        ]
    
    async def run_demo(self) -> List[Dict[str, Any]]:
        """Run demo with enhanced sample data"""
        
        print("\n" + "="*80)
        print("ENHANCED ENTITY DATA AGGREGATOR DEMO")
        print("="*80)
        print("Processing structured entity inputs with enhanced metadata")
        print("Output format: X (2010-2025), Y (values with None for missing)")
        print("Enhanced fields: Data_Source_Name, DataSource_URL, Is_Disruptor")
        
        # Get sample data
        sample_data = self.get_sample_input_data()
        
        print(f"\nInput Data ({len(sample_data)} entities):")
        for i, entity in enumerate(sample_data, 1):
            disruptor_status = " (Disruptor)" if entity.get('Is_Disruptor') else ""
            source_info = f" - Source: {entity.get('Data_Source_Name', 'N/A')}" if entity.get('Data_Source_Name') else ""
            print(f"  {i}. {entity['Entity_Name']} - {entity['Metric']} in {entity['Region']} ({entity['Unit']}){disruptor_status}{source_info}")
        
        print(f"\nProcessing entities...")
        
        # Process entities
        results = await self.aggregator.process_entities(sample_data)
        
        # Display results
        print(f"\nPROCESSING COMPLETED")
        print("="*80)
        
        for i, result in enumerate(results, 1):
            print(f"\nENTITY {i}: {result['Entity_Name']}")
            print(f"   Region: {result['Region']}")
            print(f"   Metric: {result['Metric']} ({result['Unit']})")
            print(f"   Is Disruptor: {result.get('Is_Disruptor', 'N/A')}")
            print(f"   Priority Source: {result.get('Data_Source_Name', 'N/A')}")
            print(f"   Quality Score: {result['Quality_Score']}")
            print(f"   Data Sources: {len(result['DataSource_URLs'])} URLs")
            
            # Show data summary
            Y_data = result['Y']
            valid_values = [y for y in Y_data if y is not None]
            
            if valid_values:
                print(f"   Data Points: {len(valid_values)}/16 years (2010-2025)")
                print(f"   Value Range: {min(valid_values):.1f} - {max(valid_values):.1f} {result['Unit']}")
                
                # Show sample data
                sample_years_values = []
                for year, value in zip(result['X'], result['Y']):
                    if value is not None:
                        sample_years_values.append(f"{year}: {value:.1f}")
                        if len(sample_years_values) >= 3:
                            break
                
                if sample_years_values:
                    print(f"   Sample Data: {', '.join(sample_years_values)}")
            else:
                print(f"   Data Points: 0/16 years - No data found")
            
            if 'Error' in result:
                print(f"   Error: {result['Error']}")
        
        # Export results
        export_info = export_results_to_formats(results, "enhanced_demo_results")
        print(f"\nResults exported:")
        for format_type, filename in export_info.items():
            print(f"   {format_type.upper()}: {filename}")
        
        print(f"\nDEMO COMPLETED!")
        print("="*80)
        
        return results

# Main execution functions

async def main_demo():
    """Run the main demo with enhanced format"""
    
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        print("Please set GROQ_API_KEY environment variable")
        print("   export GROQ_API_KEY='your_api_key_here'")
        return
    
    demo = EntityDemo(api_key)
    return await demo.run_demo()

async def process_custom_entities():
    """Process custom entity input with enhanced fields"""
    
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        print("Please set GROQ_API_KEY environment variable")
        return
    
    print("\nCUSTOM ENTITY PROCESSING (Enhanced Format)")
    print("="*50)
    
    # Get user input
    entities = []
    while True:
        print(f"\nEntity {len(entities) + 1} (press Enter on Entity Name to finish):")
        
        entity_name = input("Entity Name: ").strip()
        if not entity_name:
            break
        
        entity_type = input("Entity Type: ").strip() or "Technology"
        curve_type = input("Curve Type: ").strip() or "Adoption"
        region = input("Region: ").strip()
        metric = input("Metric: ").strip()
        metric_category = input("Metric Category: ").strip() or "Annual"
        unit = input("Unit: ").strip()
        
        # Enhanced fields
        data_source_name = input("Data Source Name (optional): ").strip() or None
        datasource_url = input("DataSource URL (optional): ").strip() or None
        is_disruptor_input = input("Is Disruptor? (y/n, optional): ").strip().lower()
        is_disruptor = None
        if is_disruptor_input in ['y', 'yes', 'true']:
            is_disruptor = True
        elif is_disruptor_input in ['n', 'no', 'false']:
            is_disruptor = False
        
        if not all([entity_name, region, metric, unit]):
            print("Missing required fields. Skipping entity.")
            continue
        
        entities.append({
            "Entity_Name": entity_name,
            "Entity_Type": entity_type,
            "Curve_Type": curve_type,
            "Region": region,
            "Metric": metric,
            "Metric_Category": metric_category,
            "Unit": unit,
            "Data_Source_Name": data_source_name,
            "DataSource_URL": datasource_url,
            "Is_Disruptor": is_disruptor
        })
    
    if not entities:
        print("No entities to process.")
        return
    
    print(f"\nProcessing {len(entities)} entities...")
    
    try:
        results = await process_entity_list(entities, api_key)
        
        # Display results
        print(f"\nProcessing completed!")
        for result in results:
            valid_data = [y for y in result['Y'] if y is not None]
            print(f"{result['Entity_Name']}: {len(valid_data)}/16 data points")
        
        # Export
        export_info = export_results_to_formats(results, "custom_enhanced_results")
        print(f"\nResults exported to: {', '.join(export_info.values())}")
        
    except Exception as e:
        print(f"Processing failed: {e}")

# Entry point
if __name__ == "__main__":
    print("ENHANCED ENTITY DATA AGGREGATOR")
    print("="*40)
    print("Choose an option:")
    print("1. Run Demo with Enhanced Sample Data")
    print("2. Process Custom Entities (Enhanced Format)")
    print("3. Test API Connection")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        asyncio.run(main_demo())
    elif choice == "2":
        asyncio.run(process_custom_entities())
    elif choice == "3":
        api_key = os.getenv('GROQ_API_KEY')
        if api_key:
            print("API key found")
            # Test with enhanced entity format
            test_data = [{
                "Entity_Name": "Solar PV",
                "Entity_Type": "Technology",
                "Curve_Type": "Adoption",
                "Region": "USA",
                "Metric": "Capacity",
                "Metric_Category": "Annual",
                "Unit": "GW",
                "Data_Source_Name": "EIA",
                "DataSource_URL": None,
                "Is_Disruptor": True
            }]
            
            async def test_api():
                try:
                    result = await process_entity_list(test_data, api_key)
                    print("API connection successful")
                    print(f"Test result: {len([y for y in result[0]['Y'] if y is not None])} data points found")
                except Exception as e:
                    print(f"API test failed: {e}")
            
            asyncio.run(test_api())
        else:
            print("GROQ_API_KEY not set")
    else:
        print("Invalid choice. Running demo...")
        asyncio.run(main_demo())
