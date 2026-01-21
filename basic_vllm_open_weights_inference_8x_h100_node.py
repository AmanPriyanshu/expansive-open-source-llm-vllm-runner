import gc
import json
import re
import torch
from vllm import LLM, SamplingParams
from typing import List, Tuple, Union, Optional

class BaseVLLMInference:
    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 8,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 16384,
        temperature: float = 0.2,
        max_tokens: int = 10000,
        trust_remote_code: bool = True
    ):
        self.model_path = model_path
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.trust_remote_code = trust_remote_code
        
        self.llm = None
        self.is_reasoning_model = False
        
    def _initialize_llm(self):
        if self.llm is None:
            self.llm = LLM(
                model=self.model_path,
                tensor_parallel_size=self.tensor_parallel_size,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                trust_remote_code=self.trust_remote_code
            )
    
    def _format_messages(self, system_prompt: str, user_prompt: str) -> List[dict]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=False
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            if self.is_reasoning_model:
                reasoning, answer = self._extract_reasoning(text)
                results.append((reasoning, answer))
            else:
                results.append(text)
        
        return results
    
    def _extract_reasoning(self, text: str) -> Tuple[str, str]:
        return "", text
    
    def cleanup(self):
        if self.llm is not None:
            del self.llm
            self.llm = None
        gc.collect()
        torch.cuda.empty_cache()

class GPTOSSInference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = True
    
    def _extract_reasoning(self, text: str) -> Tuple[str, str]:
        pattern = r'<\|channel\|>analysis<\|message\|>(.*?)<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>(.*)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
            output = match.group(2).strip()
            return reasoning, output
        return "", text

class Qwen3NextInference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "Qwen/Qwen3-Next-80B-A3B-Instruct"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class Qwen3Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "Qwen/Qwen3-30B-A3B",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-0.6B"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = True
    
    def _extract_reasoning(self, text: str) -> Tuple[str, str]:
        pattern = r'<think>(.*?)</think>\s*(.*)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
            output = match.group(2).strip()
            return reasoning, output
        return "", text

class Qwen25Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen2.5-32B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        
        if ("7B" in model_name) or ("1.5B" in model_name):
            kwargs["tensor_parallel_size"] = 4
        if "0.5B" in model_name:
            kwargs["tensor_parallel_size"] = 2
        
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class LLaMA3Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "meta-llama/Llama-3.3-70B-Instruct",
        "meta-llama/Llama-3.1-70B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.2-3B-Instruct",
        "meta-llama/Llama-3.2-1B-Instruct"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class LLaMA4Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "meta-llama/Llama-4-Scout-17B-16E-Instruct"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class Gemma3Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "google/gemma-3-27b-it",
        "google/gemma-3-12b-it",
        "google/gemma-3-4b-it",
        "google/gemma-3-1b-it"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        if "1b" in model_name:
            kwargs["tensor_parallel_size"] = 4
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class Granite4Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "ibm-granite/granite-4.0-350m",
        "ibm-granite/granite-4.0-1b",
        "ibm-granite/granite-4.0-micro"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        if ("350m" in model_name) or ("4.0-tiny-preview" in model_name):
            kwargs["tensor_parallel_size"] = 4
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class LFM2Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "LiquidAI/LFM2-8B-A1B",
        "LiquidAI/LFM2-2.6B",
        "LiquidAI/LFM2-1.2B",
        "LiquidAI/LFM2-700M",
        "LiquidAI/LFM2-350M"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class SmolLM2Inference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "HuggingFaceTB/SmolLM2-135M-Instruct"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        kwargs["max_model_len"] = 8192
        kwargs["max_tokens"] = 6000
        if ("360M" in model_name) or ("135M" in model_name):
            kwargs["tensor_parallel_size"] = 1

        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class DeepSeekR1DistillInference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        if ("7B" in model_name) or ("1.5B" in model_name):
            kwargs["tensor_parallel_size"] = 4
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = True
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=False
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            if self.is_reasoning_model:
                reasoning, answer = self._extract_reasoning(text)
                results.append((reasoning, answer))
            else:
                results.append(text)
        
        return results
    
    def _extract_reasoning(self, text: str) -> Tuple[str, str]:
        pattern = r'^(.*?)</think>\s*(.*)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
            output = match.group(2).strip()
            return reasoning, output
        return "", text

class MobileLLMInference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "facebook/MobileLLM-R1.5-950M",
        "facebook/MobileLLM-R1.5-360M",
        "facebook/MobileLLM-R1.5-140M"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        kwargs["tensor_parallel_size"] = 1
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = True
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=False
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            if self.is_reasoning_model:
                reasoning, answer = self._extract_reasoning(text)
                results.append((reasoning, answer))
            else:
                results.append(text)
        
        return results
    
    def _extract_reasoning(self, text: str) -> Tuple[str, str]:
        pattern = r'<think>(.*?)</think>\s*(.*)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
            output = match.group(2).strip()
            return reasoning, output
        return "", text

class Ministral3InstructInference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "mistralai/Ministral-3-14B-Instruct-2512",
        "mistralai/Ministral-3-8B-Instruct-2512",
        "mistralai/Ministral-3-3B-Instruct-2512"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = False
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=True
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            results.append(("INSTRUCT_MODEL_NO_REASONING", text))
        
        return results

class Ministral3ReasoningInference(BaseVLLMInference):
    ALLOWED_MODELS = [
        "mistralai/Ministral-3-14B-Reasoning-2512",
        "mistralai/Ministral-3-8B-Reasoning-2512",
        "mistralai/Ministral-3-3B-Reasoning-2512"
    ]
    
    def __init__(self, model_name: str, **kwargs):
        assert model_name in self.ALLOWED_MODELS, f"Model must be one of {self.ALLOWED_MODELS}"
        super().__init__(model_path=model_name, **kwargs)
        self.model_name = model_name
        self.is_reasoning_model = True
    
    def inference_all(
        self,
        user_prompts: List[str],
        system_prompts: List[str]
    ) -> List[Union[str, Tuple[str, str]]]:
        assert len(user_prompts) == len(system_prompts), "Prompts length mismatch"
        
        self._initialize_llm()
        
        messages_list = [
            self._format_messages(sys, usr) 
            for sys, usr in zip(system_prompts, user_prompts)
        ]
        
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            skip_special_tokens=False
        )
        
        outputs = self.llm.chat(messages_list, sampling_params=sampling_params, use_tqdm=True)
        
        results = []
        for output in outputs:
            text = output.outputs[0].text
            if self.is_reasoning_model:
                reasoning, answer = self._extract_reasoning(text)
                results.append((reasoning, answer))
            else:
                results.append(text)
        
        return results
    
    def _extract_reasoning(self, text: str) -> Tuple[str, str]:
        pattern = r'<think>(.*?)</think>\s*(.*)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
            output = match.group(2).strip()
            return reasoning, output
        return "", text

def run_inference_tests(family_classes: List, test_prompts: List[Tuple[str, str]], output_path: str = "./test_outputs.json"):
    system_prompts = [p[0] for p in test_prompts]
    user_prompts = [p[1] for p in test_prompts]
    
    results = []
    
    for family_class in family_classes:
        for model_name in family_class.ALLOWED_MODELS:
            inference = family_class(model_name=model_name)
            outputs = inference.inference_all(user_prompts, system_prompts)
            
            for (sys_prompt, usr_prompt), output in zip(test_prompts, outputs):
                if isinstance(output, tuple):
                    reasoning, answer = output
                else:
                    reasoning, answer = "", output
                
                result_dict = {
                    "model_name": model_name,
                    "system_prompt": sys_prompt,
                    "prompt": usr_prompt,
                    "reasoning": reasoning,
                    "output": answer
                }
                results.append(result_dict)
            
            inference.cleanup()
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    test_prompts = [
        ("You are a helpful assistant.", "What is 2+2?"),
        ("You are a math tutor.", "Explain the Pythagorean theorem."),
        ("You are a coding expert.", "Write a Python function to reverse a string.")
    ]
    MODEL_FAMILY_NAMES = [
        GPTOSSInference, # (2)
        Qwen3NextInference, # (1)
        Qwen3Inference, # (7)                         --> 10
        Qwen25Inference, # (7)
        LLaMA3Inference, # (5)
        LLaMA4Inference, # (1)
        Gemma3Inference, # (4)                        --> 25
        Granite4Inference, # (3)
        LFM2Inference, # (5)
        SmolLM2Inference, # (3)
        DeepSeekR1DistillInference, # (6)
        MobileLLMInference, # (3)                     --> 45
        Ministral3InstructInference, # (3)
        Ministral3ReasoningInference, # (3)             --> 51

    ]
    run_inference_tests(MODEL_FAMILY_NAMES, test_prompts)
