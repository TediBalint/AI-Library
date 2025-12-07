using AI_Library.Machine_Learning.Neural_Networks.Engine;


namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
	public interface ILayer
	{
		public List<Value> Forward(List<Value> x);
		public List<Value> Parameters();
	}
}
