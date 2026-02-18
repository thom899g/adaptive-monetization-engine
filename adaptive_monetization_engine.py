from dataclasses import dataclass, field
import logging
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from reinforcement_learning.agent import Agent
from strategy.strategies import MonetizationStrategy
from risk_management.risk_assessor import RiskAssessor

# Initialize logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='adaptive_monetization_engine.log'
)
logger = logging.getLogger(__name__)

@dataclass
class State:
    """Represents the current state of the monetization engine."""
    market_conditions: Dict[str, float]  # Current market conditions
    customer_behavior: Dict[str, int]     # Customer behavior metrics
    competitive Landscape: List[str]      # Competitors' strategies
    risk_level: Optional[float] = None   # Current risk level

@dataclass
class Action:
    """Represents an action taken by the monetization engine."""
    strategy_name: str  # Name of the strategy being applied
    parameters: Dict[str, float]  # Parameters for the strategy
    timestamp: int      # Timestamp when the action was taken

class AdaptiveMonetizationEngine:
    def __init__(self):
        self.agent = Agent()
        self.strategies = MonetizationStrategy.get_strategies()
        self.risk_assessor = RiskAssessor()
        self.current_state: Optional[State] = None
        self.reward_history: List[float] = []
        
    def process_data(self, data: Dict[str, pd.DataFrame]) -> State:
        """Processes raw data into a state representation.
        
        Args:
            data: Dictionary of pandas DataFrames containing market,
                  customer behavior, and competitive landscape data
            
        Returns:
            State object representing the current engine state
        """
        try:
            # Process market conditions
            market_conditions = self._process_market_data(data['market'])
            
            # Process customer behavior
            customer_behavior = self._process_customer_data(data['customer'])
            
            # Extract competitive landscape
            competitive_landscape = data.get('competition', {})
            
            state = State(
                market_conditions=market_conditions,
                customer_behavior=customer_behavior,
                competitive_Landscape=list(competitive_landscape.keys()),
            )
            
            return state
            
        except Exception as e:
            logger.error(f"Data processing failed: {str(e)}")
            raise
        
    def _process_market_data(self, df: pd.DataFrame) -> Dict[str, float]:
        """Processes market data into a dictionary of metrics."""
        # Calculate key market metrics
        try:
            return {
                'market_growth': df['revenue'].pct_change().mean(),
                'competition_density': len(df[df['competitor_count'] > 0]),
                'customer_demand': df['demand'].max()
            }
            
        except Exception as e:
            logger.error(f"Market data processing failed: {str(e)}")
            raise
            
    def _process_customer_data(self, df: pd.DataFrame) -> Dict[str, int]:
        """Processes customer behavior data into a dictionary of metrics."""
        try:
            return {
                'customer_engagement': df['engagement_score'].mean(),
                'conversion_rate': df['converted'].sum() / len(df),
                'churn_rate': df['churned'].sum() / len(df)
            }
            
        except Exception as e:
            logger.error(f"Customer data processing failed: {str(e)}")
            raise
            
    def evaluate_strategy(self, state: State) -> Action:
        """Evaluates the best strategy given the current state."""
        try:
            # Evaluate all strategies
            evaluations = []
            for strat in self.strategies:
                score = self._score_strategy(strat, state)
                evaluations.append({'strategy': strat, 'score': score})
                
            # Sort by score and select top performer
            evaluations.sort(key=lambda x: x['score'], reverse=True)
            best_strat = evaluations[0]['strategy']
            
            # Generate action parameters
            params = self._generate_parameters(state)
            
            return Action(
                strategy_name=best_strat.name,
                parameters=params,
                timestamp=pd.Timestamp.now().value
            )
            
        except Exception as e:
            logger.error(f"Strategy evaluation failed: {str(e)}")
            raise
        
    def _score_strategy(self, strategy: MonetizationStrategy, state: State) -> float:
        """Scores a given strategy based on current state."""
        try:
            # Calculate potential revenue
            revenue = strategy.calculate_revenue(state.market_conditions)
            
            # Assess risk level
            risk_level = self.risk_assessor.assess_risk(strategy, state)
            
            # Combine into score (normalize for demonstration purposes)
            return (revenue * 0.7) - (risk_level * 0.3)
            
        except Exception as e:
            logger.error(f"Strategy scoring failed: {str(e)}")
            raise
        
    def _generate_parameters(self, state: State) -> Dict[str, float]:
        """Generates parameters for the selected strategy."""
        try:
            # Simple parameter generation logic
            return {
                'price_point': np.random.uniform(
                    low=state.market_conditions['market_growth'],
                    high=state.market_conditions['market_growth'] * 1.5
                ),
                'discount_rate': max(0, min(0.3, state.customer_behavior['conversion_rate'] / 2)),
                'ad_budget': state.market_conditions['customer_demand'] * 1000
            }
            
        except Exception as e:
            logger.error(f"Parameter generation failed: {str(e)}")
            raise
            
    def apply_action(self, action: Action) -> float:
        """Applies an action and returns the reward."""
        try:
            # Apply strategy
            self.agent.apply_strategy(action)
            
            # Calculate reward (simplified for demonstration)
            reward = self._calculate_reward(action)
            
            # Store in history
            self.reward_history.append(reward)
            
            return reward
            
        except Exception as e:
            logger.error(f"Action application failed: {str(e)}")
            raise
        
    def _calculate_reward(self, action: Action) -> float:
        """Calculates the reward for a given action."""
        try:
            # Calculate immediate revenue
            revenue = self.agent.get_revenue(action.strategy_name)
            
            # Calculate risk incurred
            risk = self.risk_assessor