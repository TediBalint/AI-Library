using AI_Library.Machine_Learning.Neural_Networks;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using AI_Library.Utils;
using TestProject.LLMProject;
using TestProject.MakeMore;

namespace TestProject
{
	public class Program
	{
		public class SEQMakemoreModel : Model
		{
			public SEQMakemoreModel()
			{
				forward_layers = [
					new LinearLayer(27, 32),
					new LayerNorm(32),
					new ReLU(),
					new LinearLayer(32, 32),
					new LayerNorm(32),
					new ReLU(),
					new LinearLayer(32, 27)
				];
				param_layers = [.. forward_layers];
			}
		}
		private static void SEQMakemoreModelTest()
		{
			RandomGen.SetSeed(42);
			Model model = new SEQMakemoreModel();
			SEQMakemore m = new SEQMakemore("names.txt", model);
			m.train(max_words: 1000);
			for (int i = 0; i < 50; i++) Console.WriteLine(m.inference());
		}

		private static void RNNMakemoreModelTest()
		{
			RandomGen.SetSeed(42);
			RNNMakemore m = new RNNMakemore("names.txt", 27);
			m.Train();
			for (int i = 0; i < 10; i++) Console.WriteLine(m.inference());
		}
		private static void TrainLLMTest()
		{
			RandomGen.SetSeed(42);
			LLM llm = new LLM("LLMProject/small_data/");
			llm.model.Load("model_1.tbh");
			Thread t = new Thread(() =>
			{
				llm.Train(max_sentences: 100, print_every: 10);
			}, 1024 * 1024 * 8);
			t.Start();
			t.Join();
			llm.model.Save("model_1.tbh");
		}
		private static void LoadLLMTest()
		{
			LLM llm = new LLM("LLMProject/small_data/");
			llm.model.Load("model_1.tbh");
			Console.WriteLine(llm.Inference("Mit csinál?", evaluate:true));
		}

		private static void DecisionTreeTest()
		{

		}

		static void Main(string[] args)
		{
			SeriesTests.BasicTests();
			//SEQMakemoreModelTest();
		}
	}
}
