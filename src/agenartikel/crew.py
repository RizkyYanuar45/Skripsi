import os
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List

# Konfigurasi DeepSeek LLM dengan parameter optimasi
deepseek_llm = LLM(
    model="deepseek/deepseek-v4-flash",
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    temperature=0.8,  # Sedikit lebih kreatif untuk konten pilar yang menarik
    max_tokens=8000,  # Batas maksimal untuk artikel 'Epic' 2000+ kata
)

@CrewBase
class Agenartikel():
    """Agenartikel crew - Tim Penulis Artikel dengan 3 Agent yang Dioptimasi untuk Kecepatan"""

    agents: List[BaseAgent]
    tasks: List[Task]

    @agent
    def researcher(self) -> Agent:
        """Agent untuk riset cepat dan efisien"""
        return Agent(
            config=self.agents_config['researcher'],
            llm=deepseek_llm,
            verbose=True,
            max_iter=5,  # Batasi iterasi
            memory=False,  # Disabled - requires OpenAI embeddings
            cache=True,   # Enable caching
        )

    @agent
    def writer(self) -> Agent:
        """Agent untuk menulis artikel dengan cepat"""
        return Agent(
            config=self.agents_config['writer'],
            llm=deepseek_llm,
            verbose=True,
            max_iter=5,
            memory=False,  # Disabled - requires OpenAI embeddings
            cache=True,
        )

    @agent
    def editor(self) -> Agent:
        """Agent untuk editing final yang efisien"""
        return Agent(
            config=self.agents_config['editor'],
            llm=deepseek_llm,
            verbose=True,
            max_iter=3,  # Editor butuh iterasi lebih sedikit
            memory=False,  # Disabled - requires OpenAI embeddings
            cache=True,
        )

    @agent
    def fast_checker(self) -> Agent:
        """Agent untuk pengecekan cepat - dioptimasi untuk kecepatan maksimal"""
        # LLM khusus dengan temperature rendah untuk respons cepat dan konsisten
        fast_llm = LLM(
            model="deepseek/deepseek-chat",
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            temperature=0.4,  # Sangat rendah untuk akurasi pengecekan fakta maksimal
            max_tokens=2000,   # Batas output lebih besar untuk validasi mendalam
        )
        return Agent(
            config=self.agents_config['fast_checker'],
            llm=fast_llm,
            verbose=True,
            max_iter=2,      # Iterasi minimal
            memory=False,    # Disabled untuk kecepatan
            cache=True,      # Enable caching
        )

    @task
    def research_task(self) -> Task:
        """Task untuk riset cepat"""
        return Task(
            config=self.tasks_config['research_task'],
            output_file='research_content.md'
        )

    @task
    def writing_task(self) -> Task:
        """Task untuk menulis artikel"""
        return Task(
            config=self.tasks_config['writing_task'],
            output_file='draft_article.md'
        )

    @task
    def editing_task(self) -> Task:
        """Task untuk editing final"""
        return Task(
            config=self.tasks_config['editing_task'],
            output_file='artikel_final.md'
        )

    @task
    def fast_check_task(self) -> Task:
        """Task untuk pengecekan cepat sebelum publish"""
        return Task(
            config=self.tasks_config['fast_check_task'],
            output_file='fact_check_results.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the Agenartikel crew - Dioptimasi untuk Kecepatan"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            memory=False,  # Disabled - requires OpenAI embeddings
            cache=True,   # Enable caching
            max_rpm=100,  # Rate limiting
        )
