using AI_Library.Data.Dataset;
using AI_Library.Data.NLP;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TestProject.LLMProject
{
	public class LLM
	{
		private NLPDataset dataset;
		private Vocab vocab;
		public LLM(string folder_path) 
		{
			dataset = new NLPDataset(folder_path);
			vocab = dataset.vocab;
			
		}
		public void DatasetTest()
		{
			Console.WriteLine(dataset.Count);
			foreach (var item in dataset[6])
			{
				Console.Write(vocab.itos[(int)(item.data)]);
				Console.Write(" ");
			}
			Console.WriteLine();
		}
		public void Train()
		{

		}
		public void Inference(string input)
		{

		}
	}
}
