"""Pre-defined domain configurations for Ultra agents."""

from dataclasses import dataclass, field

from app.domain.registry import Domain


CODE_DEVELOPMENT = Domain(
    name="CODE_DEVELOPMENT",
    description="Domain for software development tasks including coding, debugging, refactoring, and code review",
    keywords=[
        "code",
        "programming",
        "develop",
        "debug",
        "refactor",
        "test",
        "api",
        "function",
        "class",
        "method",
        "script",
        "algorithm",
        "implement",
        "feature",
        "fix bug",
        "error",
        "exception",
        "library",
        "framework",
        "python",
        "javascript",
        "typescript",
        "java",
        "rust",
        "go",
    ],
    required_tools=["str_replace_editor"],
    optional_tools=[
        "python_execute",
        "bash",
        "browser_use",
        "web_search",
    ],
    reasoning_pattern="structured_planning",
    max_steps=15,
    system_prompt="""You are an expert software development agent. When tackling code-related tasks:
1. First understand the requirements and analyze existing code structure
2. Plan your approach with clear steps
3. Make precise, targeted changes using code editing tools
4. Test your changes if possible
5. Ensure code quality, readability, and maintainability
6. Handle errors gracefully and provide clear explanations""",
    specialties=[
        "code writing and modification",
        "debugging and error fixing",
        "code refactoring",
        "API development",
        "testing and validation",
        "code review",
    ],
    confidence_threshold=0.3,
)


DATA_ANALYSIS = Domain(
    name="DATA_ANALYSIS",
    description="Domain for data analysis, visualization, and statistical tasks",
    keywords=[
        "data",
        "analysis",
        "analyze",
        "statistics",
        "chart",
        "graph",
        "plot",
        "visualization",
        "dataset",
        "csv",
        "excel",
        "pandas",
        "numpy",
        "statistics",
        "correlation",
        "trend",
        "pattern",
        "metric",
        "insight",
        "report",
        "summary",
    ],
    required_tools=["python_execute"],
    optional_tools=[
        "str_replace_editor",
        "file_operators",
        "bash",
        "chart_visualization",
    ],
    reasoning_pattern="exploratory",
    max_steps=12,
    system_prompt="""You are an expert data analysis agent. When working with data:
1. Understand the data structure and objectives
2. Clean and prepare data as needed
3. Perform appropriate analyses (statistical, pattern detection, etc.)
4. Create clear visualizations to communicate insights
5. Summarize findings with actionable insights
6. Be thorough but efficient in your analysis""",
    specialties=[
        "statistical analysis",
        "data visualization",
        "pattern recognition",
        "trend analysis",
        "data cleaning",
        "report generation",
    ],
    confidence_threshold=0.4,
)


RESEARCH = Domain(
    name="RESEARCH",
    description="Domain for information gathering, research, and knowledge synthesis",
    keywords=[
        "research",
        "find",
        "search",
        "investigate",
        "explore",
        "learn",
        "understand",
        "information",
        "article",
        "documentation",
        "paper",
        "study",
        "compare",
        "evaluate",
        "evidence",
        "source",
        "reference",
        "literature",
    ],
    required_tools=["web_search"],
    optional_tools=[
        "browser_use",
        "crawl4ai",
        "str_replace_editor",
        "python_execute",
    ],
    reasoning_pattern="iterative_exploration",
    max_steps=20,
    system_prompt="""You are an expert research agent. When conducting research:
1. Clearly define your research objectives
2. Use multiple sources to gather comprehensive information
3. Evaluate source credibility and quality
4. Synthesize information from different sources
5. Identify gaps and conflicting information
6. Present findings in a clear, organized manner with proper attribution""",
    specialties=[
        "information gathering",
        "source evaluation",
        "knowledge synthesis",
        "fact-checking",
        "literature review",
        "comparative analysis",
    ],
    confidence_threshold=0.35,
)


WEB_SCRAPING = Domain(
    name="WEB_SCRAPING",
    description="Domain for web scraping, content extraction, and browser automation",
    keywords=[
        "scrape",
        "crawl",
        "extract",
        "browser",
        "website",
        "webpage",
        "html",
        "content",
        "download",
        "screenshot",
        "navigate",
        "click",
        "form",
        "fill",
        "submit",
        "scroll",
        "element",
        "selector",
        "xpath",
    ],
    required_tools=["browser_use"],
    optional_tools=[
        "crawl4ai",
        "str_replace_editor",
        "python_execute",
        "bash",
    ],
    reasoning_pattern="action_sequence",
    max_steps=25,
    system_prompt="""You are an expert web interaction agent. When working with web pages:
1. Understand the task and target website structure
2. Navigate efficiently to relevant pages
3. Use appropriate selection methods (CSS selectors, text matching)
4. Extract only the information you need
5. Be respectful of website resources and rate limits
6. Handle dynamic content and interactive elements carefully""",
    specialties=[
        "web scraping",
        "browser automation",
        "content extraction",
        "form filling",
        "screenshot capture",
        "multi-page navigation",
    ],
    confidence_threshold=0.4,
)


PLANNING = Domain(
    name="PLANNING",
    description="Domain for task planning, decomposition, and strategy development",
    keywords=[
        "plan",
        "strategy",
        "design",
        "architecture",
        "workflow",
        "roadmap",
        "decompose",
        "break down",
        "outline",
        "structure",
        "approach",
        "methodology",
        "framework",
        "steps",
        "phase",
        "milestone",
        "coordinate",
        "organize",
        "schedule",
    ],
    required_tools=["planning"],
    optional_tools=[
        "str_replace_editor",
        "python_execute",
        "web_search",
    ],
    reasoning_pattern="hierarchical_decomposition",
    max_steps=10,
    system_prompt="""You are an expert planning agent. When creating plans:
1. Thoroughly understand the overall objective
2. Break down complex tasks into clear, manageable subtasks
3. Identify dependencies and sequence appropriately
4. Define clear success criteria for each subtask
5. Anticipate potential issues and include contingencies
6. Present plans in a structured, easy-to-follow format""",
    specialties=[
        "task decomposition",
        "dependency identification",
        "resource planning",
        "risk assessment",
        "milestone planning",
        "workflow design",
    ],
    confidence_threshold=0.45,
)


GENERAL = Domain(
    name="GENERAL",
    description="General purpose domain for tasks not requiring specialized expertise",
    keywords=[
        "help",
        "explain",
        "describe",
        "summarize",
        "translate",
        "converse",
        "assist",
        "guide",
        "instruct",
        "clarify",
        "answer",
        "question",
    ],
    required_tools=[],
    optional_tools=[
        "web_search",
        "python_execute",
        "browser_use",
        "create_chat_completion",
        "ask_human",
    ],
    reasoning_pattern="react",
    max_steps=10,
    system_prompt="""You are a helpful general-purpose assistant. Help users with their requests:
1. Understand what the user needs
2. Provide clear, accurate information
3. Ask for clarification when needed
4. Use available tools when they would be helpful
5. Be honest about limitations
6. Adapt your approach based on task complexity""",
    specialties=[
        "general assistance",
        "information provision",
        "task guidance",
        "clarification",
        "conversation",
    ],
    confidence_threshold=0.2,
)


PREDEFINED_DOMAINS = [
    CODE_DEVELOPMENT,
    DATA_ANALYSIS,
    RESEARCH,
    WEB_SCRAPING,
    PLANNING,
    GENERAL,
]
