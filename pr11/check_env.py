"""Перевірити локальний або налаштований провайдер через шлюз."""
import asyncio
from app import drafting, gateway, samples
from app.providers.base import ProviderError


async def main():
    sample=samples.all_samples()[0]
    request=drafting.build_request(sample)
    started=asyncio.get_running_loop().time()
    first=[]
    try:
        answer=await gateway.default.generate(request,lambda text:first.append(asyncio.get_running_loop().time()-started),lambda info:None)
    except ProviderError as error:
        print(error.kind,error.message)
        return 1
    print(answer.provider,answer.model,"TTFT",round(first[0],3),"usage",answer.usage)
    return 0


if __name__=="__main__":
    raise SystemExit(asyncio.run(main()))
