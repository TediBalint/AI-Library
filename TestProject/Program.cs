using AI_Library.Data.Dataset;
using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Optim;
using AI_Library.Utils;
using System.Diagnostics;

namespace TestProject
{
	public class Program
	{
		public class MakeMoreModel : Model
		{
			public MakeMoreModel()
			{
				layers.Add(new LinearLayer(27, 32));
				layers.Add(new LayerNorm(32));
				layers.Add(new ActivationLayer(Functional.ReLU));
				layers.Add(new LinearLayer(32, 32));
				layers.Add(new LayerNorm(32));
				layers.Add(new ActivationLayer(Functional.ReLU));
				layers.Add(new LinearLayer(32, 27));
			}
		}
		static void Main(string[] args)
		{
			RandomGen.SetSeed(42);
			Model model = new MakeMoreModel();
			Makemore m = new Makemore("names.txt", model);
			m.train(max_words:10000);
			for (int i = 0; i < 10; i++) Console.WriteLine(m.inference());
		}
		
	}
}
