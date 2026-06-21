from abc import ABC, abstractmethod

class IRustPlusBot(ABC):
    
    @abstractmethod
    async def open_turrets(self, isOpen : bool) -> str:
        pass

    @abstractmethod
    async def search_item(self, item_name : str) -> list[dict[str, any]]:
        pass


class IAIClass(ABC):
    
    @abstractmethod
    async def invoke(self, message : str) -> str:
        pass
