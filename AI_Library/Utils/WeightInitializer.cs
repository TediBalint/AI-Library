using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Utils
{
	public static class WeightInitializer
	{
		public static (List<Value>, Value) GenNeuronWeights(int size, WeightInitMode mode)
		{
			return mode switch
			{
				WeightInitMode.Zero => GenerateConstant(size, 0),
				WeightInitMode.One => GenerateConstant(size, 1),
				WeightInitMode.SmallRandom => (RandomGen.GetRandList(-0.1, 0.1, size), 0),
				WeightInitMode.MedRandom => (RandomGen.GetRandList(-0.5, 0.5, size), 0),
				WeightInitMode.BigRandom => (RandomGen.GetRandList(-1.0, 1.0, size), 0),
				WeightInitMode.Xavier => (GenerateXavier(size, size), 0),
				WeightInitMode.Kaiming => (GenerateKaiming(size), 0),
				WeightInitMode.Sparse => (GenerateSparse(size), 0),
				_ => throw new Exception("Unknown weight initialization mode")
			};
		}
		private static (List<Value>, Value) GenerateConstant(int size, double val)
		{
			return ([.. Enumerable.Repeat(val, size)], val);
		}

		private static List<Value> GenerateXavier(int n_in, int n_out)
		{
			double bound = Math.Sqrt(6.0 / (n_in + n_out));
			return RandomGen.GetRandList(-bound, bound, n_in);
		}

		private static List<Value> GenerateKaiming(int n_in)
		{
			double std = Math.Sqrt(2.0 / n_in);
			List<Value> output = new List<Value>();
			for (int i = 0; i < n_in; i++)
			{
				double u1 = 1.0 - RandomGen.rand.NextDouble();
				double u2 = 1.0 - RandomGen.rand.NextDouble();
				double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
				output.Add(new Value(z * std));
			}
			return output;
		}

		public static List<Value> GenerateSparse(int size, double density=0.1)
		{
			List<Value> output = new List<Value>();
			for (int i = 0; i < size; i++)
			{
				if (RandomGen.rand.NextDouble() < density) output.Add(new Value(RandomGen.rand.NextDouble() * 0.1));
				else output.Add(new Value(0.0));
			}
			return output;
		}

	}
	public enum WeightInitMode
	{
		Zero,
		One,
		SmallRandom,
		MedRandom,
		BigRandom,
		Xavier,
		Kaiming,
		Sparse
	}
}
